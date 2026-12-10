"""Compare age strata using 50-candidate galleries from existing cross-visit distances."""
import csv
import gzip
from itertools import groupby
from math import comb
from pathlib import Path

import numpy as np

from n2_signal_qc import read_rows, write_rows


RESULTS = Path(__file__).resolve().parents[1] / "results"
OTHERS = 49
REPEATS = 2000
SEED = 20261203


def main():
    previous = {int(r["nsrrid"]): r for r in read_rows(RESULTS / "n2_identification_by_participant.csv")}
    layer_counts = {}
    individuals = []
    seen = set()
    with gzip.open(RESULTS / "n2_identification_candidates.csv.gz", "rt", newline="") as stream:
        for sid_str, query in groupby(csv.DictReader(stream), key=lambda r: r["shhs1_nsrrid"]):
            sid = int(sid_str)
            group = list(query)
            ids = np.array([int(r["shhs2_nsrrid"]) for r in group])
            distances = np.array([float(r["airm_distance"]) for r in group])
            prior = previous[sid]
            low, rank, n = (int(prior[k]) for k in ("age_low", "self_rank", "candidates"))
            if (sid in seen or len(group) != n or len(np.unique(ids)) != n or ids[rank-1] != sid
                    or not np.isfinite(distances).all() or np.any(np.diff(distances) < 0)
                    or any(int(previous[int(j)]["age_low"]) != low for j in ids)):
                raise ValueError(f"Invalid saved gallery for {sid}")
            seen.add(sid)
            true = distances[rank-1]
            others = distances[ids != sid]
            if np.any(others == true):
                raise ValueError(f"Self-distance tie requires an explicit rule for {sid}")
            row = dict(nsrrid=sid, age_low=low, full_candidates=n, full_self_rank=rank,
                       repeats=0, sampled_hits="", sampled_top1_pct="", exact_top1_pct="")
            if n >= OTHERS+1:
                rng = np.random.default_rng([SEED, sid])
                # Partial Fisher-Yates shuffle, one independent pool per repetition.
                pool = np.tile(np.arange(len(others), dtype=np.int16), (REPEATS, 1))
                rep = np.arange(REPEATS)
                hit = np.ones(REPEATS, dtype=bool)
                for slot in range(OTHERS):
                    j = rng.integers(slot, len(others), size=REPEATS)
                    picked = pool[rep, j]
                    hit &= true < others[picked]
                    pool[rep, j] = pool[:, slot]  # the retired slot is never sampled again
                exact = comb(n-rank, OTHERS) / comb(n-1, OTHERS)
                row.update(repeats=REPEATS, sampled_hits=int(hit.sum()),
                           sampled_top1_pct=100*hit.mean(), exact_top1_pct=100*exact)
                if low not in layer_counts:
                    layer_counts[low] = np.zeros(REPEATS, dtype=int)
                layer_counts[low] += hit
            individuals.append(row)
    if seen != set(previous):
        raise ValueError("Incomplete candidate archive")
    summary = []
    def summarize(label, rows, counts):
        n = len(rows)
        rec = dict(age_group=label, participants=n,
                   original_top1_pct=100*np.mean([r["full_self_rank"] == 1 for r in rows]),
                   sampled_top1_pct="", exact_top1_pct="", chance_pct="",
                   draw_p025_pct="", draw_p975_pct="")
        if counts is not None:
            rates = counts * (100/n)
            rec.update(sampled_top1_pct=rates.mean(), exact_top1_pct=np.mean([r["exact_top1_pct"] for r in rows]),
                       chance_pct=100/(OTHERS+1), draw_p025_pct=np.quantile(rates,0.025),
                       draw_p975_pct=np.quantile(rates,0.975))
        summary.append(rec)
    for low, items in groupby(sorted(individuals,key=lambda r:r["age_low"]), key=lambda r:r["age_low"]):
        summarize(f"{low}-{low+4}",list(items),layer_counts.get(low))
    summarize("eligible_all",[r for r in individuals if r["repeats"]],sum(layer_counts.values()))
    write_rows(RESULTS / "n2_50_candidates_by_age.csv",summary)
    write_rows(RESULTS / "n2_50_candidates_by_person.csv",sorted(individuals,key=lambda r:r["nsrrid"]))


if __name__ == "__main__":
    main()
