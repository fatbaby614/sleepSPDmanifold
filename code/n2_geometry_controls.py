"""Compare distances and nightly matrix components on the locked C4/A1 cohort."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from n2_identification import RESULTS, airm_distances
from n2_lead_duration import locked_inputs
from n2_representation_comparison import ranks_and_probabilities
from n2_top1_bootstrap import bootstrap_means


def main():
    ids, ages, _, matrices, epoch_diagonal = locked_inputs()
    prior = pd.read_csv(RESULTS / "n2_representation_by_person.csv")
    prior = prior[prior.direction == "forward"].set_index("nsrrid").loc[ids]
    np.testing.assert_array_equal(ages, prior.age_low)
    scales = np.sqrt(matrices.diagonal(axis1=-2, axis2=-1))
    correlations = matrices / (scales[..., :, None] * scales[..., None, :])
    values, vectors = np.linalg.eigh(matrices)
    assert values.min() > 0
    log_matrix = (vectors * np.log(values)[..., None, :]) @ vectors.swapaxes(-1, -2)
    scores = pd.DataFrame(index=prior.index)
    for age in np.unique(ages):
        i = np.flatnonzero(ages == age)
        for method, features in [
            ("full_logeuclidean", log_matrix), ("night_diagonal", 2*np.log(scales)),
            ("epoch_diagonal", epoch_diagonal)
        ]:
            x = features[i].reshape(len(i), 2, -1)
            d = cdist(x[:, 0], x[:, 1])
            scores.loc[ids[i], method] = ranks_and_probabilities(d)[1]
        for method, features in [("full_airm", matrices), ("night_correlation", correlations)]:
            d = np.stack([airm_distances(q, features[i, 1]) for q in features[i, 0]])
            scores.loc[ids[i], method] = ranks_and_probabilities(d)[1]
    np.testing.assert_allclose(scores.full_airm, prior.full_top1_pct)
    np.testing.assert_allclose(scores.epoch_diagonal, prior.diagonal_top1_pct)
    scores.to_csv(RESULTS / "n2_geometry_by_person.csv")
    summary = []
    for method in scores:
        diff = (scores.full_airm - scores[method]).to_numpy()
        draws = sum(bootstrap_means(diff[ages == age], int(age)) * (ages == age).sum()
                    for age in np.unique(ages)) / len(ids)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        summary.append(dict(method=method, n=len(ids), rate_pct=scores[method].mean(),
                            full_minus_method_pp=diff.mean(), ci_low=lo, ci_high=hi))
    table = pd.DataFrame(summary)
    table.to_csv(RESULTS / "n2_geometry_controls.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
