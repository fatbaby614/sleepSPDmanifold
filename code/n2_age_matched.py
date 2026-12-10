"""Run the 200-epoch N2 analysis. Usage: python code/n2_age_matched.py SHHS_ROOT"""
import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree

# Each process operates on one night; parallel BLAS adds overhead for 6x6 matrices.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, resample_poly, sosfiltfilt
from n2_signal_qc import BANDPASS, FS, NOTCH, read_rows, write_rows


SEED = 20261203
EPOCHS = 200
BANDS = [(0.5, 4), (4, 8), (8, 12), (12, 16), (16, 30), (30, 45)]
FILTERS = [butter(4, band, btype="bandpass", fs=FS, output="sos") for band in BANDS]
RESULTS = Path(__file__).resolve().parents[1] / "results"


def to_125(epochs, fs):
    if fs == FS:
        return epochs
    ratio = Fraction(FS, fs)
    return resample_poly(epochs, ratio.numerator, ratio.denominator, axis=1)


def choose_epochs(indices, night_length, rng):
    quarters = np.minimum(4 * indices // night_length, 3)
    pools = [indices[quarters == q] for q in range(4)]
    capacities = np.array([len(pool) for pool in pools])
    quotas = np.minimum(capacities, EPOCHS // 4)
    while quotas.sum() < EPOCHS:
        available = np.flatnonzero(quotas < capacities)
        least = available[quotas[available] == quotas[available].min()]
        chosen = rng.permutation(least)[:EPOCHS - quotas.sum()]
        quotas[chosen] += 1
    selected = np.sort(np.concatenate([rng.choice(pool, size=q, replace=False)
                                       for pool, q in zip(pools, quotas)]))
    return selected, quotas


def night_matrix(signal, fs, selected):
    # True adjacent EEG guards avoid splicing disjoint N2 epochs before filtering.
    # Reflect only at the two recording boundaries.
    continuous = signal.reshape(-1)
    offsets = np.arange(-5 * fs, 35 * fs)
    positions = (selected[:, None] * (30 * fs) + offsets) % (2 * (len(continuous) - 1))
    positions = np.minimum(positions, 2 * (len(continuous) - 1) - positions)
    windows = to_125(continuous[positions].astype(np.float64), fs)
    envelopes = []
    for sos in FILTERS:
        filtered = sosfiltfilt(sos, windows, axis=1)
        amplitude = np.abs(hilbert(filtered, axis=1)[:, 5 * FS:35 * FS])
        envelopes.append(np.log(amplitude.reshape(EPOCHS, 150, 25).mean(axis=2) + 1e-6))
    features = np.stack(envelopes, axis=1)
    features -= features.mean(axis=2, keepdims=True)
    cov = features @ features.transpose(0, 2, 1) / 149
    cov += (1e-6 * np.trace(cov, axis1=1, axis2=2) / 6)[:, None, None] * np.eye(6)
    return intrinsic_mean(cov)


def intrinsic_mean(cov):
    # Karcher iteration, with an explicit residual in the whitened tangent space.
    mean = cov.mean(axis=0)
    for _ in range(100):
        vals, vecs = np.linalg.eigh(mean)
        root = (vecs * np.sqrt(vals)) @ vecs.T
        invroot = (vecs / np.sqrt(vals)) @ vecs.T
        vals, vecs = np.linalg.eigh(invroot @ cov @ invroot)
        if np.any(vals <= 0):
            raise ValueError("Non-positive eigenvalue in an epoch covariance")
        update = ((vecs * np.log(vals)[:, None, :]) @ vecs.transpose(0, 2, 1)).mean(axis=0)
        if np.linalg.norm(update) < 1e-8:
            return mean
        vals, vecs = np.linalg.eigh(update)
        mean = root @ ((vecs * np.exp(vals)) @ vecs.T) @ root
        mean = (mean + mean.T) / 2
    raise RuntimeError("AIRM mean did not converge")


def process_night(job):
    root, sid, visit, before, expected = job
    wave = f"shhs{visit}"
    stem = f"{wave}-{sid}"
    xml = root / "shhs/polysomnography/annotations-events-profusion" / wave / (stem+"-profusion.xml")
    tree = ElementTree.parse(xml)
    stages = [int(node.text) for node in tree.findall("SleepStages/SleepStage")]
    indices = np.flatnonzero(np.asarray(stages) == 2)
    if tree.findtext("EpochLength") != "30" or len(indices) != before:
        raise ValueError(f"{stem}: unexpected staging")
    with np.load(root / "shhs/handle" / wave / (stem+".npz"), allow_pickle=True) as z:
        if not np.array_equal(np.flatnonzero(z["y"] == 2), indices):
            raise ValueError(f"{stem}: N2 index mismatch")
        info = z["channel_info"].item()
        if isinstance(info, list):
            info = info[0]
        secondary = [k for k in z.files if k.lower().startswith("eeg") and k != "EEG"
                     and (info.get(k, {}).get("fs") or 0) >= 100]
        if len(secondary) != 1:
            raise ValueError(f"{stem}: ambiguous second EEG lead")
        keep = np.ones(before, dtype=bool)
        primary = z["EEG"]
        fs = int(info["EEG"]["fs"])
        for key in ("EEG", secondary[0]):
            data = primary if key == "EEG" else z[key]
            if data.shape[1] != fs * 30 or info[key]["fs"] != fs:
                raise ValueError(f"{stem}: inconsistent sampling rate")
            epochs = to_125(data[indices].astype(np.float64), fs)
            filtered = filtfilt(*NOTCH, sosfiltfilt(BANDPASS, epochs, axis=1), axis=1)
            keep &= (np.ptp(filtered, axis=1) < 200) & (filtered.std(axis=1) > 0.5)
        if keep.sum() != expected:
            raise ValueError(f"{stem}: {keep.sum()} accepted, expected {expected}")
        selected, quota = choose_epochs(indices[keep], len(stages),
                                        np.random.default_rng([SEED, sid, visit]))
        matrix = night_matrix(primary, fs, selected)
    return sid, visit, matrix, selected, quota


def try_night(job):
    try:
        return process_night(job), None
    except Exception as error:
        return None, f"shhs{job[2]}-{job[1]}: {error!r}"


def cohort(root):
    qc = read_rows(RESULTS / "n2_signal_qc_by_participant.csv")
    meta = read_rows(root / "_audit/out/shhs_longitudinal_psg_pairs.csv")
    ages = {int(row["nsrrid"]): float(row["age_1"]) for row in meta}
    eligible = sorted((row for row in qc if int(row["pair_min_after"]) >= EPOCHS),
                      key=lambda row: int(row["nsrrid"]))
    ids = np.array([int(row["nsrrid"]) for row in eligible])
    age = np.array([ages[sid] for sid in ids])
    if len(ids) != 2217 or len(set(ids)) != len(ids) or not np.isfinite(age).all():
        raise ValueError("Locked cohort or baseline age mismatch")
    strata = (age // 5 * 5).astype(int)
    rows = []
    for lo in np.unique(strata):
        n = int(np.sum(strata == lo))
        if n < 2:
            raise ValueError("Age stratum without an eligible mismatch")
        rows.append(dict(age_low=int(lo), age_high=int(lo+4), participants=n,
                         partners_each=n-1, directed_mismatches=n*(n-1)))
    write_rows(RESULTS / "n2_200_age_strata.csv", rows)
    return eligible, ids, age, strata


def extract(root, workers, eligible, ids):
    path = RESULTS / "n2_200_nights.npz"
    fingerprint = hashlib.sha256(Path(__file__).read_bytes() +
                                 (RESULTS / "n2_signal_qc_by_participant.csv").read_bytes()).hexdigest()
    if path.exists():
        with np.load(path) as saved:
            if str(saved["fingerprint"]) != fingerprint or not np.array_equal(saved["nsrrid"], ids):
                raise ValueError("Existing night archive has different inputs or settings")
            matrices, indices, quotas = [saved[k] for k in ("matrices","epoch_indices","quarter_counts")]
    else:
        matrices = np.full((len(ids), 2, 6, 6), np.nan)
        indices = np.full((len(ids), 2, EPOCHS), -1, dtype=np.int32)
        quotas = np.zeros((len(ids), 2, 4), dtype=np.int16)
    def save():
        temp = path.with_suffix(".tmp.npz")
        np.savez(temp, nsrrid=ids, matrices=matrices, epoch_indices=indices,
                 quarter_counts=quotas, fingerprint=fingerprint)
        temp.replace(path)
    jobs = []
    for j, row in enumerate(eligible):
        for visit in (1, 2):
            if not np.isfinite(matrices[j, visit-1]).all():
                jobs.append((root, int(ids[j]), visit, int(row[f"shhs{visit}_before"]),
                             int(row[f"shhs{visit}_after"])))
    if jobs:
        errors = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            try:
                for n, (result, error) in enumerate(pool.map(try_night, jobs), 1):
                    if error is not None:
                        errors.append(error)
                        print(error, flush=True)
                        continue
                    sid, v, matrix, selected, quota = result
                    j = np.searchsorted(ids, sid)
                    matrices[j,v-1], indices[j,v-1], quotas[j,v-1] = matrix, selected, quota
                    if n % 50 == 0:
                        save()
                        print(f"{len(ids)*2-len(jobs)+n}/{len(ids)*2} nights", flush=True)
            finally:
                save()
        if errors:
            raise RuntimeError("\n".join(errors))
    if not (np.isfinite(matrices).all() and (np.linalg.eigvalsh(matrices) > 0).all()
            and (np.diff(indices,axis=-1) > 0).all() and (quotas.sum(axis=-1) == EPOCHS).all()):
        raise ValueError("Incomplete or invalid night archive")
    return matrices


def compare(ids, age, strata, matrices):
    rows = []
    groups = []
    for lo in np.unique(strata):
        members = np.flatnonzero(strata == lo)
        first, second = matrices[members,0], matrices[members,1]
        vals, vecs = np.linalg.eigh(first)
        whiten = (vecs / np.sqrt(vals)[:,None,:]) @ vecs.transpose(0,2,1)
        distances = np.empty((len(members), len(members)))
        for i, invroot in enumerate(whiten):
            eig = np.linalg.eigvalsh(invroot @ second @ invroot)
            distances[i] = np.linalg.norm(np.log(eig), axis=1)
        if not np.isfinite(distances).all():
            raise ValueError("Invalid cross-visit distance")
        groups.append(distances)
        for i, j in enumerate(members):
            others = np.delete(distances[i], i)
            true = float(distances[i,i])
            wrong = float(np.median(others))
            rows.append(dict(nsrrid=ids[j], baseline_age=age[j], age_low=lo,
                             eligible_partners=len(others), true_distance=true,
                             mismatch_median=wrong, paired_difference=wrong-true))
    write_rows(RESULTS / "n2_200_distances.csv", sorted(rows,key=lambda r:r["nsrrid"]))
    true = np.array([r["true_distance"] for r in rows])
    wrong = np.array([r["mismatch_median"] for r in rows])
    diff = wrong-true
    # Test the observed matched median under exchangeability within each age stratum.
    rng = np.random.default_rng(SEED)
    draws = 9999
    hits = 0
    for _ in range(draws):
        null = np.concatenate([d[np.arange(len(d)), rng.permutation(len(d))] for d in groups])
        hits += np.median(null) <= np.median(true)
    summary = dict(n=len(rows), true_median=np.median(true), mismatch_median=np.median(wrong),
                   difference_q25=np.quantile(diff,0.25), difference_median=np.median(diff),
                   difference_q75=np.quantile(diff,0.75), positive=int(np.sum(diff>0)),
                   positive_pct=100*np.mean(diff>0), directed_mismatches=sum(d.size-len(d) for d in groups),
                   permutation_hits=int(hits), permutations=draws, permutation_p=(hits+1)/(draws+1))
    write_rows(RESULTS / "n2_200_comparison.csv", [summary])
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    eligible, ids, age, strata = cohort(args.root)
    compare(ids, age, strata, extract(args.root, args.workers, eligible, ids))
