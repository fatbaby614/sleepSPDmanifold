"""Audit SHHS equipment and compare age-only and equipment-matched galleries."""
import argparse
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from n2_identification import RESULTS, airm_distances
from n2_top1_bootstrap import bootstrap_means


def probability(distance, eligible, size):
    n = eligible.sum(axis=1)
    true = distance.diagonal()[:, None]
    assert np.isfinite(distance).all() and np.all(((distance == true) & eligible).sum(axis=1) == 1)
    worse = ((distance > true) & eligible).sum(axis=1)
    return np.array([100 * comb(int(w), size-1) / comb(int(k)-1, size-1)
                     if k >= size else np.nan for k, w in zip(n, worse)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="SHHS root containing shhs/datasets")
    args = parser.parse_args()
    prior = pd.read_csv(RESULTS / "n2_representation_by_person.csv")
    people = prior.query("direction == 'forward'").set_index("nsrrid").sort_index()
    assert len(people) == 2197 and people.index.is_unique
    cols = ["monitor_id", "headbox_id"]
    visits = []
    for visit in (1, 2):
        path = args.root / "shhs/datasets" / f"shhs{visit}-dataset-0.21.0.csv"
        table = pd.read_csv(path, encoding="latin1", usecols=["nsrrid", *cols]).set_index("nsrrid")
        assert table.index.is_unique
        visits.append(table.loc[people.index])
    audit = []
    for col in cols:
        first, second = (v[col] for v in visits)
        valid = (first > 0) & (second > 0)
        audit.append(dict(field=col, first_recorded=first.count(), second_recorded=second.count(),
                          first_positive=(first>0).sum(), second_positive=(second>0).sum(),
                          both_positive=valid.sum(), equal_positive_codes=((first==second)&valid).sum()))
    pd.DataFrame(audit).to_csv(RESULTS / "n2_equipment_metadata.csv", index=False)
    with np.load(RESULTS / "n2_200_nights.npz") as z:
        indices = pd.Index(z["nsrrid"]).get_indexer(people.index)
        assert min(indices) >= 0
        matrices = z["matrices"][indices]
    with np.load(RESULTS / "n2_representation_features.npz") as z:
        np.testing.assert_array_equal(z["nsrrid"], people.index)
        diag = z["log_diagonal"]
    frames = []
    for age, idx in people.groupby("age_low").indices.items():
        ids = people.index[idx]
        full = np.stack([airm_distances(q, matrices[idx,1]) for q in matrices[idx,0]])
        diagonal = cdist(diag[idx,0], diag[idx,1])
        for direction, devices, distances in [
            ("forward", visits[1], (full, diagonal)), ("reverse", visits[0], (full.T, diagonal.T))
        ]:
            reference = prior[prior.direction == direction].set_index("nsrrid").loc[ids]
            unrestricted = np.ones(full.shape, dtype=bool)
            for size in (50, 10):
                base = [probability(d, unrestricted, size) for d in distances]
                if size == 50:
                    np.testing.assert_allclose(base, reference[["full_top1_pct","diagonal_top1_pct"]].values.T)
                for fields in ([cols[0]], [cols[1]], cols):
                    codes = devices.loc[ids, fields].to_numpy()
                    valid = (codes > 0).all(axis=1)
                    mask = (codes[:,None,:] == codes[None,:,:]).all(axis=2)
                    keep = valid & (mask.sum(axis=1) >= size)
                    if not keep.any():
                        continue
                    restricted = [probability(d[np.ix_(valid,valid)], mask[np.ix_(valid,valid)], size)
                                  for d in distances]
                    frames.append(pd.DataFrame(dict(nsrrid=ids[keep], age_low=age, direction=direction,
                        equipment="+".join(fields), candidates=size, age_full=base[0][keep],
                        age_diag=base[1][keep], matched_full=restricted[0][keep[valid]],
                        matched_diag=restricted[1][keep[valid]])))
    rows = pd.concat(frames, ignore_index=True)
    rows["full_change"] = rows.matched_full - rows.age_full
    rows["matched_gain"] = rows.matched_full - rows.matched_diag
    rows["gain_change"] = rows.matched_gain - (rows.age_full - rows.age_diag)
    rows.to_csv(RESULTS / "n2_equipment_by_person.csv", index=False)
    summary = []
    for (direction, equipment, size), group in rows.groupby(["direction","equipment","candidates"]):
        row = dict(direction=direction, equipment=equipment, candidates=size, participants=len(group))
        for col in ["age_full","age_diag","matched_full","matched_diag","full_change","matched_gain","gain_change"]:
            row[col] = group[col].mean()
            if col in ("full_change","matched_gain","gain_change"):
                boot = sum(len(g)*bootstrap_means(g[col].to_numpy(),int(a))
                           for a,g in group.groupby("age_low")) / len(group)
                row[col+"_lo"], row[col+"_hi"] = np.percentile(boot,[2.5,97.5])
        summary.append(row)
    df = pd.DataFrame(summary)
    df.to_csv(RESULTS / "n2_equipment_summary.csv", index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
