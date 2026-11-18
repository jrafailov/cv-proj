import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from aigi.metrics import auroc, bootstrap_auroc


@pytest.mark.parametrize("seed", range(5))
def test_auroc_matches_sklearn(seed):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, 200)
    scores = rng.normal(size=200) + labels
    assert auroc(labels, scores) == pytest.approx(roc_auc_score(labels, scores))


def test_auroc_with_ties_matches_sklearn():
    labels = [0, 0, 1, 1, 0, 1]
    scores = [0.1, 0.5, 0.5, 0.9, 0.5, 0.1]
    assert auroc(labels, scores) == pytest.approx(roc_auc_score(labels, scores))


def test_auroc_extremes():
    assert auroc([0, 0, 1, 1], [0, 1, 2, 3]) == 1.0
    assert auroc([0, 0, 1, 1], [3, 2, 1, 0]) == 0.0
    assert auroc([0, 1], [5, 5]) == 0.5


def test_auroc_needs_both_classes():
    with pytest.raises(ValueError):
        auroc([1, 1], [0.2, 0.3])


def test_bootstrap_interval_contains_point_estimate():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 300)
    scores = rng.normal(size=300) + labels
    lo, hi = bootstrap_auroc(labels, scores, n_resamples=200)
    assert lo < auroc(labels, scores) < hi
    assert 0 <= lo < hi <= 1
