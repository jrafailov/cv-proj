"""AUROC and its bootstrap interval. Label 1 is fake, higher score means more fake."""

import numpy as np
import pandas as pd


def auroc(labels, scores) -> float:
    """Rank-based AUROC (Mann-Whitney U), ties count as half."""
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=float)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC needs at least one real and one fake")
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_auroc(labels, scores, n_resamples: int = 1000, seed: int = 0, level: float = 0.95):
    """Percentile interval from resampling reals and fakes separately, so every resample has both."""
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=float)
    pos, neg = scores[labels], scores[~labels]
    rng = np.random.default_rng(seed)
    stats = np.empty(n_resamples)
    resample_labels = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
    for i in range(n_resamples):
        s = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        stats[i] = auroc(resample_labels, s)
    alpha = (1 - level) / 2
    return float(np.quantile(stats, alpha)), float(np.quantile(stats, 1 - alpha))
