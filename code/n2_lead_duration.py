"""Replicate the lead and duration comparisons with one command: python code/n2_lead_duration.py SHHS_ROOT"""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from n2_age_matched import EPOCHS, FILTERS, FS, RESULTS, SEED, intrinsic_mean, to_125
from n2_signal_qc import read_rows
from n2_representation_comparison import FREQ
import numpy as np
from scipy.signal import hilbert, sosfiltfilt, welch


DRAWS = 20
BLOCK = 100
FEATURE_KEYS = ("c3_full", "c3_diagonal", "c3_spectrum", "c4_short_full", "c4_short_diagonal")


def epoch_features(signal, fs, selected, need_spectrum):
    continuous = signal.reshape(-1)
    last = continuous.size - 1
    offsets = np.arange(-5*fs, 35*fs)
    positions = (selected[:, None] * (30*fs) + offsets) % (2*last)
    windows = to_125(continuous[np.minimum(positions, 2*last-positions)].astype(np.float64), fs)
    center = slice(5*FS, 35*FS)
    spectrum = None
    if need_spectrum:
        freq, psd = welch(windows[:,center], fs=FS, window="hann", nperseg=4*FS,
                          noverlap=2*FS, detrend="constant", axis=1)
        keep = (freq >= FREQ[0]) & (freq <= FREQ[-1])
        np.testing.assert_array_equal(freq[keep], FREQ)
        power = psd[:,keep].mean(axis=0)
        spectrum = np.log(power/power.sum())
    envelopes = []
    for sos in FILTERS:
        amplitude = np.abs(hilbert(sosfiltfilt(sos, windows, axis=1), axis=1)[:,center])
        envelopes.append(np.log(amplitude.reshape(EPOCHS, 150, 25).mean(axis=2)+1e-6))
    values = np.stack(envelopes, axis=1)
    values -= values.mean(axis=2, keepdims=True)
    cov = values @ values.transpose(0,2,1) / 149
    cov += (1e-6*np.trace(cov, axis1=1, axis2=2)/6)[:,None,None] * np.eye(6)
    return cov, np.log(cov.diagonal(axis1=1, axis2=2)), spectrum


def nested_indices(sid, visit, draw):
    # Four consecutive *eligible indices*, not necessarily contiguous clock-time epochs.
    rng = np.random.default_rng([SEED, int(sid), int(visit), draw])
    choices = rng.permuted(np.broadcast_to(np.arange(4),(50,4)), axis=1)
    ordered = 4*np.arange(50)[:,None]+choices
    return np.sort(ordered[:,0]), np.sort(ordered[:,:2].ravel())


def night(job):
    root, sid, visit, selected, c4_ref, diag_ref = job
    wave = f"shhs{visit}"
    with np.load(root/"shhs/handle"/wave/f"{wave}-{sid}.npz", allow_pickle=True) as z:
        info = z["channel_info"].item()
        if isinstance(info,list):
            info = info[0]
        second = [k for k,v in info.items()
                  if "".join(str(v.get("original_name","")).upper().split()) in {"EEG(SEC)","EEGSEC","EEG2"}]
        if len(second)!=1 or not np.all(z["y"][selected]==2):
            raise ValueError(f"{wave}-{sid}: ambiguous secondary lead or non-N2 epoch")
        fs = int(info["EEG"]["fs"])
        c3 = z[second[0]]
        c4 = z["EEG"]
        if info[second[0]]["fs"]!=fs or c3.shape!=c4.shape or c3.shape[1]!=30*fs:
            raise ValueError(f"{wave}-{sid}: inconsistent signal shape or rate")
    c3_cov, c3_logdiag, psd = epoch_features(c3, fs, selected, True)
    c4_cov, c4_logdiag, _ = epoch_features(c4, fs, selected, False)
    np.testing.assert_allclose(intrinsic_mean(c4_cov), c4_ref, atol=1e-9, rtol=0)
    np.testing.assert_allclose(c4_logdiag.mean(axis=0), diag_ref, atol=1e-9, rtol=0)
    full = np.empty((DRAWS,2,6,6))
    diag = np.empty((DRAWS,2,6))
    for draw in range(DRAWS):
        for k, subset in enumerate(nested_indices(sid, visit, draw)):
            full[draw,k] = intrinsic_mean(c4_cov[subset])
            diag[draw,k] = c4_logdiag[subset].mean(axis=0)
    return intrinsic_mean(c3_cov), c3_logdiag.mean(axis=0), psd, full, diag


def locked_inputs():
    with np.load(RESULTS/"n2_representation_features.npz") as z:
        ids, old_diag = z["nsrrid"], z["log_diagonal"]
    with np.load(RESULTS/"n2_200_nights.npz") as z:
        ix = np.searchsorted(z["nsrrid"],ids)
        np.testing.assert_array_equal(z["nsrrid"][ix],ids)
        selected, old_full = z["epoch_indices"][ix], z["matrices"][ix]
    records = {int(r["nsrrid"]):r for r in read_rows(RESULTS/"n2_50_candidates_by_person.csv")}
    groups = np.array([int(records[i]["age_low"]) for i in ids])
    if len(set(ids))!=2197 or np.unique(groups,return_counts=True)[1].min()<50:
        raise ValueError("Locked cohort differs from 50-candidate analysis")
    return ids, groups, selected, old_full, old_diag


def extract(root, workers, ids, selected, old_full, old_diag):
    cache = RESULTS/"n2_lead_duration_features"
    cache.mkdir(exist_ok=True)
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for arr in (ids,selected,old_full,old_diag):
        digest.update(arr.tobytes())
    signature = digest.hexdigest()
    jobs = [(root,int(sid),v+1,selected[i,v],old_full[i,v],old_diag[i,v])
            for i,sid in enumerate(ids) for v in (0,1)]
    paths = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0,len(jobs),BLOCK):
            chunk = jobs[start:start+BLOCK]
            path = cache/f"nights_{start:04d}.npz"
            paths.append(path)
            if path.exists():
                with np.load(path) as f:
                    if str(f["signature"])!=signature or len(f["ids"])!=len(chunk):
                        raise ValueError(f"Incompatible checkpoint: {path}")
                continue
            values = list(pool.map(night,chunk))
            arrays = {k:np.stack(x) for k,x in zip(FEATURE_KEYS,zip(*values))}
            if any(not np.isfinite(x).all() for x in arrays.values()):
                raise ValueError("Non-finite night features")
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, signature=signature, ids=[j[1] for j in chunk],
                     visits=[j[2] for j in chunk], **arrays)
            tmp.replace(path)
            print(f"{start+len(chunk)}/{len(jobs)} nights",flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    ids, groups, selected, full, diagonal = locked_inputs()
    paths = extract(args.root,args.workers,ids,selected,full,diagonal)
    from n2_lead_duration_statistics import evaluate
    evaluate(paths,ids,groups,full,diagonal)


if __name__=="__main__":
    main()
