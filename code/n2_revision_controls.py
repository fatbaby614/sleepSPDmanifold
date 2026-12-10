"""Run the fixed-gallery age/sex and four-band sensitivity analyses for the MBEC revision."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

from n2_envelope_controls import covariance, envelopes, interval, rates
from n2_age_matched import RESULTS, intrinsic_mean
from n2_lead_duration import locked_inputs
import numpy as np
import pandas as pd


def matched_analysis(root, ids, ages, full, diagonal, prior):
    metadata = pd.read_csv(root / "shhs/datasets/shhs1-dataset-0.21.0.csv",
                           usecols=["nsrrid", "gender"]).set_index("nsrrid", verify_integrity=True)
    sex = metadata.loc[ids, "gender"].map({1: "Male", 2: "Female"}).to_numpy()
    if pd.isna(sex).any():
        raise ValueError("Missing or unexpected baseline sex code in the locked cohort")
    strata = pd.DataFrame({"age_low": ages, "sex": sex})
    counts = strata.value_counts().rename("participants").reset_index().sort_values(["age_low", "sex"])
    counts["eligible"] = counts["participants"] >= 50
    counts.to_csv(RESULTS / "n2_age_sex_strata.csv", index=False)
    groups = pd.factorize(pd.MultiIndex.from_frame(strata))[0]
    full_pct = rates(full, groups, 50)
    diagonal_pct = rates(diagonal, groups, 50)
    eligible = np.isfinite(full_pct)
    np.testing.assert_array_equal(eligible, np.isfinite(diagonal_pct))
    source = prior.loc[ids[eligible]]
    scores = strata.loc[eligible].assign(
        nsrrid=ids[eligible], age_full_pct=source.full_top1_pct.to_numpy(),
        age_diag_pct=source.diagonal_top1_pct.to_numpy(), matched_full_pct=full_pct[eligible],
        matched_diag_pct=diagonal_pct[eligible],
    )
    scores.to_csv(RESULTS / "n2_age_sex_people.csv", index=False)
    age_gain = scores.age_full_pct - scores.age_diag_pct
    matched_gain = scores.matched_full_pct - scores.matched_diag_pct
    contrasts = [
        ("age_only_gain", age_gain), ("age_sex_gain", matched_gain),
        ("age_sex_minus_age_gain", matched_gain - age_gain),
        ("age_sex_minus_age_full", scores.matched_full_pct - scores.age_full_pct),
    ]
    result = pd.DataFrame([
        dict(contrast=label, n=len(scores), pp=diff.mean(),
             **dict(zip(("lo", "hi"), interval(diff.to_numpy(), groups[eligible]))))
        for label, diff in contrasts
    ])
    result.to_csv(RESULTS / "n2_age_sex_contrasts.csv", index=False)
    print("Age/sex rates", scores.filter(like="_pct").mean().to_dict(), flush=True)
    print(result.to_string(index=False), flush=True)


def four_band_night(job):
    root, sid, visit, epochs, reference, reference_diagonal, cache, version = job
    wave = f"shhs{visit}"
    source = root / "shhs/handle" / wave / f"{wave}-{sid}.npz"
    stamp = source.stat()
    fingerprint = hashlib.sha256(version)
    fingerprint.update(np.array([stamp.st_size, stamp.st_mtime_ns], dtype=np.int64).tobytes())
    for value in (epochs, reference, reference_diagonal):
        fingerprint.update(value.tobytes())
    key = fingerprint.hexdigest()
    output = cache / f"{sid}-{visit}.npz"
    if output.exists():
        with np.load(output) as saved:
            if str(saved["key"]) == key:
                return saved["full"], saved["diag"], int(saved["fs"])
    with np.load(source, allow_pickle=True) as z:
        info = z["channel_info"].item()
        if isinstance(info, list):
            info = info[0]
        fs = int(info["EEG"]["fs"])
        signal = z["EEG"]
        if signal.shape[1] != fs * 30 or fs / 2 <= 45 or not np.all(z["y"][epochs] == 2):
            raise ValueError(f"Invalid signal or selected epochs in {source.name}")
        values = envelopes(signal, fs, epochs)
    six = covariance(values)
    np.testing.assert_allclose(intrinsic_mean(six), reference, atol=1e-9, rtol=0)
    np.testing.assert_allclose(np.log(six.diagonal(axis1=1, axis2=2)).mean(axis=0),
                               reference_diagonal, atol=1e-9, rtol=0)
    four = covariance(values[:, :4])
    full = intrinsic_mean(four)
    diag = np.log(four.diagonal(axis1=1, axis2=2)).mean(axis=0)
    temp = output.with_suffix(".tmp.npz")
    np.savez(temp, key=key, full=full, diag=diag, fs=fs)
    temp.replace(output)
    return full, diag, fs


def band_analysis(root, workers, ids, ages, epochs, reference, reference_diagonal):
    cache = RESULTS / "n2_four_band_nights"
    cache.mkdir(exist_ok=True)
    version = hashlib.sha256()
    for name in ("n2_revision_controls.py", "n2_envelope_controls.py", "n2_age_matched.py"):
        version.update(Path(__file__).with_name(name).read_bytes())
    jobs = [(root, sid, visit + 1, epochs[i, visit], reference[i, visit],
             reference_diagonal[i, visit], cache, version.digest())
            for i, sid in enumerate(ids) for visit in range(2)]
    features = []
    with ProcessPoolExecutor(workers) as pool:
        for values in pool.map(four_band_night, jobs, chunksize=4):
            features.append(values)
            if len(features) % 400 == 0 or len(features) == len(jobs):
                print(f"Four-band extraction verified {len(features)}/{len(jobs)} nights", flush=True)
    full, diag, fs = map(np.array, zip(*features))
    original = pd.read_csv(RESULTS / "n2_envelope_people.csv").set_index("nsrrid").loc[ids]
    four_full = rates(full.reshape(-1, 2, 4, 4), ages, 50)
    four_diag = rates(diag.reshape(-1, 2, 4), ages, 50)
    gain = four_full - four_diag
    pd.DataFrame(dict(nsrrid=ids, age_low=ages, four_full=four_full, four_diag=four_diag)
                 ).to_csv(RESULTS / "n2_four_band_people.csv", index=False)
    rows = []
    for label, diff in [
        ("four_gain", gain),
        ("four_minus_six_gain", gain - (original.real - original.diag).to_numpy()),
        ("four_minus_five_gain", gain - (original.five - original.five_diag).to_numpy()),
    ]:
        lo, hi = interval(diff, ages)
        rows.append(dict(contrast=label, n=len(ids), pp=diff.mean(), lo=lo, hi=hi,
                         four_full_pct=four_full.mean(), four_diag_pct=four_diag.mean()))
    output = pd.DataFrame(rows)
    output.to_csv(RESULTS / "n2_four_band_contrasts.csv", index=False)
    rates_per_visit = pd.DataFrame(fs.reshape(-1, 2), columns=["SHHS1", "SHHS2"]).melt(
        var_name="visit", value_name="native_hz").value_counts().rename("n").reset_index()
    rates_per_visit.to_csv(RESULTS / "n2_revision_native_rates.csv", index=False)
    print(output.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    ids, ages, epochs, full, diagonal = locked_inputs()
    prior = pd.read_csv(RESULTS / "n2_representation_by_person.csv").query(
        "direction == 'forward'").set_index("nsrrid", verify_integrity=True).loc[ids]
    np.testing.assert_array_equal(prior.age_low, ages)
    matched_analysis(args.root, ids, ages, full, diagonal, prior)
    band_analysis(args.root, args.workers, ids, ages, epochs, full, diagonal)


if __name__ == "__main__":
    main()
