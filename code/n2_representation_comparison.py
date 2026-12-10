"""Compare three N2 representations. Run: python code/n2_representation_comparison.py SHHS_ROOT"""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from math import comb
from pathlib import Path

from n2_age_matched import EPOCHS, FILTERS, FS, RESULTS, intrinsic_mean, to_125
from n2_identification import airm_distances
from n2_signal_qc import read_rows, write_rows
from n2_top1_bootstrap import bootstrap_means
import numpy as np
from scipy.signal import hilbert, sosfiltfilt, welch
from scipy.spatial.distance import cdist


FREQ = np.arange(0.5, 45.01, 0.25)
METHODS = ("spectrum", "diagonal", "full")


def night_features(job):
    root, sid, visit, selected, reference = job
    wave = f"shhs{visit}"
    path = root / "shhs/handle" / wave / f"{wave}-{sid}.npz"
    with np.load(path, allow_pickle=True) as data:
        signal = data["EEG"]
        info = data["channel_info"].item()
        if isinstance(info, list):
            info = info[0]
        fs = int(info["EEG"]["fs"])
        if signal.shape[1] != fs * 30 or not np.all(data["y"][selected] == 2):
            raise ValueError(f"{path.name}: input differs from the stored selection")
    continuous = signal.ravel()
    last = len(continuous) - 1
    positions = (selected[:, None] * (30 * fs) + np.arange(-5*fs, 35*fs)) % (2*last)
    windows = to_125(continuous[np.minimum(positions, 2*last-positions)].astype(np.float64), fs)
    center = slice(5*FS, 35*FS)
    freq, psd = welch(windows[:, center], fs=FS, window="hann", nperseg=4*FS,
                      noverlap=2*FS, detrend="constant", scaling="density", axis=1)
    use = (freq >= 0.5) & (freq <= 45)
    np.testing.assert_array_equal(freq[use], FREQ)
    night_psd = psd[:, use].mean(axis=0)
    spectrum = np.log(night_psd / night_psd.sum())

    envelopes = []
    for filt in FILTERS:
        amplitude = np.abs(hilbert(sosfiltfilt(filt, windows, axis=1), axis=1)[:, center])
        envelopes.append(np.log(amplitude.reshape(EPOCHS, 150, 25).mean(axis=2) + 1e-6))
    feat = np.stack(envelopes, axis=1)
    feat -= feat.mean(axis=2, keepdims=True)
    cov = feat @ feat.transpose(0, 2, 1) / 149
    cov += (1e-6*np.trace(cov, axis1=1, axis2=2)/6)[:, None, None] * np.eye(6)
    # On diagonal SPD matrices, the AIRM mean is component-wise geometric.
    diagonal = np.log(cov.diagonal(axis1=1, axis2=2)).mean(axis=0)
    error = float(np.max(np.abs(intrinsic_mean(cov) - reference)))
    if error > 1e-8 or not np.isfinite(np.r_[spectrum, diagonal, error]).all():
        raise ValueError(f"{path.name}: feature or reference matrix validation failed")
    return sid, visit, spectrum, diagonal, error


def features(root, workers, archive, ids, chosen):
    cache = RESULTS / "n2_representation_features.npz"
    code = Path(__file__).read_bytes()
    key = hashlib.sha256(code + archive.read_bytes() + ids.tobytes()).hexdigest()
    with np.load(archive) as source:
        selected = source["epoch_indices"][chosen]
        matrices = source["matrices"][chosen]
    if selected.shape != (len(ids), 2, EPOCHS) or not np.all(np.diff(selected,axis=2)>0):
        raise ValueError("Invalid saved epoch indices")
    if cache.exists():
        with np.load(cache) as saved:
            if str(saved["key"]) != key or not np.array_equal(ids, saved["nsrrid"]):
                raise ValueError("Feature cache differs from the current protocol or locked cohort")
            spectra, diagonals, errors = (saved[k] for k in ("log_psd","log_diagonal","matrix_error"))
    else:
        spectra = np.full((len(ids), 2, len(FREQ)), np.nan)
        diagonals = np.full((len(ids), 2, 6), np.nan)
        errors = np.full((len(ids), 2), np.nan)
    jobs = [(root, int(ids[i]), int(v+1), selected[i,v], matrices[i,v])
            for i, v in np.argwhere(~np.isfinite(errors))]
    def save():
        temp = cache.with_suffix(".tmp.npz")
        np.savez(temp, key=key, nsrrid=ids, freq=FREQ, log_psd=spectra,
                 log_diagonal=diagonals, matrix_error=errors)
        temp.replace(cache)
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            # Limit outstanding work so failures do not queue the entire cohort on exit.
            try:
                for start in range(0,len(jobs),100):
                    for sid, visit, spectrum, diagonal, error in pool.map(night_features,jobs[start:start+100]):
                        i, v = np.searchsorted(ids,sid), visit-1
                        spectra[i,v], diagonals[i,v], errors[i,v] = spectrum, diagonal, error
                    save()
                    print(f"{np.isfinite(errors).sum()}/{errors.size} nights validated", flush=True)
            finally:
                save()
    return spectra, diagonals, matrices


def ranks_and_probabilities(distances):
    true = distances.diagonal()[:,None]
    if not np.isfinite(distances).all() or not np.all((distances == true).sum(axis=1) == 1):
        raise ValueError("Invalid distances or self-distance tie")
    ranks = 1 + np.sum(distances < true, axis=1)
    n = len(ranks)
    denominator = comb(n-1,49)
    return ranks, np.array([100*comb(n-int(rank),49)/denominator for rank in ranks])


def compare(ids, groups, prior, spectra, diagonals, matrices):
    summaries, contrasts, people = [], [], []
    group_ids = np.unique(groups)
    for direction in ("forward", "reverse"):
        probabilities = np.empty((len(ids), len(METHODS)))
        ranks = np.empty_like(probabilities, dtype=int)
        for group in group_ids:
            idx = np.flatnonzero(groups == group)
            distances = (
                cdist(spectra[idx,0], spectra[idx,1], metric="cityblock"),
                cdist(diagonals[idx,0], diagonals[idx,1], metric="euclidean"),
                np.stack([airm_distances(query, matrices[idx,1]) for query in matrices[idx,0]])
            )
            for k, d in enumerate(distances):
                ranks[idx,k], probabilities[idx,k] = ranks_and_probabilities(d if direction=="forward" else d.T)
        if direction == "forward":
            np.testing.assert_allclose(probabilities[:,2],[float(prior[s]["exact_top1_pct"]) for s in ids])
            np.testing.assert_array_equal(ranks[:,2],[int(prior[s]["full_self_rank"]) for s in ids])
        for i, sid in enumerate(ids):
            row = dict(nsrrid=sid, age_low=groups[i], direction=direction)
            for k, method in enumerate(METHODS):
                row[method+"_rank"] = ranks[i,k]
                row[method+"_top1_pct"] = probabilities[i,k]
            people.append(row)
        for k, method in enumerate(METHODS):
            summaries.append(dict(direction=direction, method=method, participants=len(ids),
                                  exact_top1_pct=probabilities[:,k].mean()))
        for k in (0,1):
            diff = probabilities[:,2] - probabilities[:,k]
            boot = sum(bootstrap_means(diff[groups==g],int(g)) * np.sum(groups==g)
                       for g in group_ids) / len(ids)
            lo, hi = np.percentile(boot,[2.5,97.5])
            contrasts.append(dict(direction=direction, contrast="full_minus_"+METHODS[k],
                                  mean_difference_pp=diff.mean(), ci95_lower_pp=lo, ci95_upper_pp=hi))
    write_rows(RESULTS / "n2_representation_by_person.csv", people)
    write_rows(RESULTS / "n2_representation_summary.csv", summaries)
    write_rows(RESULTS / "n2_representation_contrasts.csv", contrasts)
    for row in summaries+contrasts:
        print(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    archive = RESULTS / "n2_200_nights.npz"
    prior = {int(r["nsrrid"]): r for r in read_rows(RESULTS/"n2_50_candidates_by_person.csv")}
    with np.load(archive) as data:
        all_ids = data["nsrrid"]
    chosen = [i for i,s in enumerate(all_ids) if int(prior[s]["full_candidates"])>=50]
    ids = all_ids[chosen]
    groups = np.array([int(prior[s]["age_low"]) for s in ids])
    if len(ids)!=2197 or len(np.unique(groups))!=9 or not np.all(np.diff(ids)>0):
        raise ValueError("Unexpected analysis cohort")
    compare(ids, groups, prior, *features(args.root, args.workers, archive, ids, chosen))


if __name__ == "__main__":
    main()
