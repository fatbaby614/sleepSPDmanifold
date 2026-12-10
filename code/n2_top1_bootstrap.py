"""Stratified subject bootstrap of the exact 50-candidate top-1 probabilities."""
from pathlib import Path

import numpy as np

from n2_signal_qc import read_rows, write_rows


RESULTS = Path(__file__).resolve().parents[1] / "results"
DRAWS = 50_000
SEED = 20261203


def bootstrap_means(values, age_low):
    rng = np.random.default_rng([SEED, age_low])
    n = len(values)
    means = np.empty(DRAWS)
    for start in range(0, DRAWS, 500):
        block = means[start:start+500]
        indices = rng.integers(n, size=(len(block), n))
        block[:] = values[indices].mean(axis=1)
    return means


def main():
    rows = read_rows(RESULTS / "n2_50_candidates_by_person.csv")
    if len({r["nsrrid"] for r in rows}) != len(rows):
        raise ValueError("Duplicate participant")
    grouped = {}
    for row in rows:
        if int(row["full_candidates"]) >= 50:
            grouped.setdefault(int(row["age_low"]), []).append(float(row["exact_top1_pct"]))
    summaries = []
    draws = {}
    observed = {}
    for age, scores in sorted(grouped.items()):
        values = np.array(scores)
        if not np.all((values >= 0) & (values <= 100)):
            raise ValueError(f"Invalid exact probabilities for age stratum {age}")
        observed[age] = values.mean()
        draws[age] = bootstrap_means(values, age)
        lower, upper = np.percentile(draws[age], [2.5, 97.5])
        summaries.append(dict(age_group=f"{age}-{age+4}", participants=len(scores),
                              exact_top1_pct=observed[age], ci95_low_pct=lower, ci95_high_pct=upper))
    difference = draws[80] - draws[75]
    lower, upper = np.percentile(difference, [2.5, 97.5])
    all_means = np.stack(list(draws.values()))
    same_extremes = (draws[80] == all_means.max(axis=0)) & (draws[75] == all_means.min(axis=0))
    contrast = dict(contrast="80-84 minus 75-79", difference_pp=observed[80]-observed[75],
                    ci95_low_pp=lower, ci95_high_pp=upper, resamples=DRAWS, seed=SEED,
                    same_max_min_pct=100*same_extremes.mean())
    write_rows(RESULTS / "n2_50_top1_bootstrap_by_age.csv", summaries)
    write_rows(RESULTS / "n2_50_top1_bootstrap_contrast.csv", [contrast])


if __name__ == "__main__":
    main()
