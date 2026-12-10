"""Audit paired N2 epoch counts using SHHS two-lead QC and its existing full-cohort counts."""

import argparse
import csv
import random
from collections import Counter
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pyedflib
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt


THRESHOLDS = (120, 180, 200, 240)
FS = 125
BANDPASS = butter(4, [0.3, 35], fs=FS, btype="bandpass", output="sos")
NOTCH = iirnotch(50, 30, fs=FS)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def count_from_edf(psg, sid, visit, before):
    stem = f"shhs{visit}-{sid}"
    def night_file(folder, suffix):
        return psg / folder / f"shhs{visit}" / (stem + suffix)

    tree = ElementTree.parse(night_file("annotations-events-profusion", "-profusion.xml"))
    stages = [int(node.text) for node in tree.findall("SleepStages/SleepStage")]
    if tree.findtext("EpochLength") != "30" or stages.count(2) != before:
        raise ValueError(f"{stem}: Profusion staging differs from baseline")
    indices = np.flatnonzero(np.asarray(stages) == 2)
    keep = np.ones(before, dtype=bool)
    with pyedflib.EdfReader(str(night_file("edfs", ".edf"))) as edf:
        labels = ["".join(label.upper().split()) for label in edf.getSignalLabels()]
        for aliases in ({"EEG"}, {"EEG(SEC)", "EEG2", "EEGSEC"}):
            matches = [i for i, label in enumerate(labels) if label in aliases]
            if len(matches) != 1:
                raise ValueError(f"{stem}: ambiguous or absent EEG lead: {labels}")
            ch = matches[0]
            if edf.getPhysicalDimension(ch).lower() not in {"uv", "µv", "μv"}:
                raise ValueError(f"{stem}: expected microvolts")
            fs = Fraction(str(edf.getSampleFrequency(ch)))
            samples = fs * 30
            if samples.denominator != 1:
                raise ValueError(f"{stem}: nonintegral epoch size")
            if not before:
                continue
            signal = edf.readSignal(ch)
            length = int(samples)
            n_epochs = signal.size // length
            if indices[-1] >= n_epochs:
                raise ValueError(f"{stem}: annotated N2 extends beyond EEG")
            epochs = signal[:n_epochs * length].reshape(n_epochs, length)[indices]
            if fs != FS:
                ratio = FS / fs
                epochs = resample_poly(epochs, ratio.numerator, ratio.denominator, axis=1)
            filtered = filtfilt(*NOTCH, sosfiltfilt(BANDPASS, epochs, axis=1), axis=1)
            keep &= (np.ptp(filtered, axis=1) < 200) & (np.std(filtered, axis=1) > 0.5)
    return int(keep.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="SHHS root containing shhs/ and _audit/")
    args = parser.parse_args()
    results = Path(__file__).resolve().parents[1] / "results"
    cohort = read_rows(results / "n2_epochs_by_participant.csv")
    psg = args.dataset / "shhs" / "polysomnography"
    cached = {}
    for row in read_rows(args.dataset / "_audit/out/riemann_spindle_per_subject_full.csv"):
        if row["stage"] == "N2":
            key = row["nsrrid"], row["wave"]
            if key in cached:
                raise ValueError(f"Duplicate QC count for {key}")
            cached[key] = int(row["n_ep"])

    sample = set(random.Random(42).sample(sorted(cached), min(24, len(cached))))
    details = []
    sources = Counter()
    for row in cohort:
        sid = row["nsrrid"]
        record = {"nsrrid": sid}
        for visit in ("1", "2"):
            wave = "shhs" + visit
            before = int(row[wave + "_n2_epochs"])
            key = sid, visit
            after = cached.get(key)
            source = "existing_epoch_qc"
            if after is None or key in sample:
                raw = count_from_edf(psg, sid, visit, before)
                if after is not None and raw != after:
                    raise ValueError(f"{key}: EDF count {raw}, existing count {after}")
                source = "edf_recount" if after is None else "edf_verified"
                after = raw
            if not 0 <= after <= before:
                raise ValueError(f"{key}: invalid retained count {after} / {before}")
            record.update({wave + "_before": before, wave + "_after": after,
                           wave + "_removed": before - after, wave + "_source": source})
            sources[source] += 1
        for phase in ("before", "after"):
            record["pair_min_" + phase] = min(record[f"shhs{v}_{phase}"] for v in (1, 2))
        details.append(record)

    n = len(details)
    if n != len({r["nsrrid"] for r in details}):
        raise ValueError("Duplicate paired subject in baseline")
    baseline = {int(r["min_n2_epochs_per_visit"]): r
                for r in read_rows(results / "n2_threshold_retention.csv")}
    summary = []
    for k in THRESHOLDS:
        pre = sum(r["pair_min_before"] >= k for r in details)
        post = sum(r["pair_min_after"] >= k for r in details)
        if (int(baseline[k]["total_pairs"]), int(baseline[k]["retained_pairs"])) != (n, pre):
            raise ValueError(f"Baseline comparison failed at threshold {k}")
        summary.append(dict(min_epochs_per_night=k, minutes_per_night=k / 2, total_pairs=n,
                            before_pairs=pre, after_pairs=post, lost_pairs=pre-post,
                            before_pct=round(100*pre/n, 3), after_pct=round(100*post/n, 3),
                            drop_percentage_points=round(100*(pre-post)/n, 3)))
    write_rows(results / "n2_signal_qc_by_participant.csv", details)
    write_rows(results / "n2_signal_qc_thresholds.csv", summary)
    print(dict(sources), flush=True)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
