"""Rank SHHS2 candidates for every SHHS1 query within its baseline-age stratum."""
import csv
import gzip
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from n2_signal_qc import read_rows, write_rows


RESULTS = Path(__file__).resolve().parents[1] / "results"
PERMUTATIONS = 9999


def airm_distances(query, gallery):
    values, vectors = eigh(query)
    whitener = (vectors / np.sqrt(values)) @ vectors.T
    generalized_values = np.linalg.eigvalsh(whitener @ gallery @ whitener)
    return np.linalg.norm(np.log(generalized_values), axis=1)


def main():
    with np.load(RESULTS / "n2_200_nights.npz") as archive:
        ids = archive["nsrrid"]
        matrices = archive["matrices"]
    previous = {int(row["nsrrid"]): row for row in read_rows(RESULTS / "n2_200_distances.csv")}
    assert len(ids) == len(set(ids)) == len(previous) and set(ids) == set(previous)
    layers = np.array([int(previous[sid]["age_low"]) for sid in ids])
    rng = np.random.default_rng(20261203)
    null_hits = np.zeros(PERMUTATIONS, dtype=int)
    individuals, summary = [], []
    all_ranks = RESULTS / "n2_identification_candidates.csv.gz"
    with gzip.open(all_ranks, "wt", encoding="utf-8", newline="", compresslevel=5) as stream:
        writer = csv.writer(stream)
        writer.writerow(("shhs1_nsrrid", "age_low", "rank", "shhs2_nsrrid", "airm_distance"))
        for age in np.unique(layers):
            group = np.flatnonzero(layers == age)
            gallery_ids = ids[group]
            gallery = matrices[group, 1]
            n = len(group)
            winners = np.empty(n, dtype=int)
            for i, index in enumerate(group):
                sid = ids[index]
                distances = airm_distances(matrices[index, 0], gallery)
                if not np.isfinite(distances).all():
                    raise ValueError(f"Invalid AIRM distance for {sid}")
                prior = previous[sid]
                np.testing.assert_allclose([distances[i], np.median(np.delete(distances, i))],
                                           [float(prior["true_distance"]), float(prior["mismatch_median"])],
                                           rtol=1e-10, atol=1e-12)
                order = np.lexsort((gallery_ids, distances))
                rank = int(np.flatnonzero(order == i)[0]) + 1
                winners[i] = order[0]
                individuals.append(dict(nsrrid=sid, age_low=age, candidates=n, self_rank=rank,
                                        self_distance=distances[i], first_nsrrid=gallery_ids[order[0]],
                                        first_distance=distances[order[0]],
                                        first_ties=int(np.sum(distances == distances[order[0]]))))
                writer.writerows((sid, age, r, gallery_ids[j], distances[j])
                                 for r, j in enumerate(order, 1))
            hits = int(np.sum(winners == np.arange(n)))
            summary.append(dict(age_group=f"{age}-{age+4}", participants=n, top1_hits=hits,
                                top1_pct=100*hits/n, chance_expected_hits=1, chance_pct=100/n))
            # Keep the predictions fixed; permute true SHHS2 identities within this layer.
            for draw in range(PERMUTATIONS):
                null_hits[draw] += np.count_nonzero(winners == rng.permutation(n))
    total = sum(r["top1_hits"] for r in summary)
    groups = len(summary)
    summary.append(dict(age_group="all", participants=len(ids), top1_hits=total,
                        top1_pct=100*total/len(ids), chance_expected_hits=groups,
                        chance_pct=100*groups/len(ids)))
    write_rows(RESULTS / "n2_identification_by_age.csv", summary)
    write_rows(RESULTS / "n2_identification_by_participant.csv",
               sorted(individuals, key=lambda r: r["nsrrid"]))
    exceed = int((null_hits >= total).sum())
    print("Null counts >= observed:", exceed, "/", PERMUTATIONS,
          "one-sided p:", (1+exceed)/(1+PERMUTATIONS))
    print("Queries with tied first place:", sum(r["first_ties"] > 1 for r in individuals))
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
