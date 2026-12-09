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


def fixed_fpr_threshold(labels, scores, target_fpr: float = 0.05) -> float:
    """Score threshold where target_fpr of reals (label 0) score above it."""
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=float)
    reals = scores[~labels]
    if len(reals) == 0:
        raise ValueError("need at least one real to set a threshold")
    return float(np.quantile(reals, 1 - target_fpr))


def fpr_at_threshold(real_scores, threshold: float) -> float:
    """Fraction of reals scoring above threshold."""
    real_scores = np.asarray(real_scores, dtype=float)
    if len(real_scores) == 0:
        raise ValueError("need at least one real")
    return float(np.mean(real_scores > threshold))


def fnr_at_threshold(fake_scores, threshold: float) -> float:
    """Fraction of fakes scoring at or below threshold."""
    fake_scores = np.asarray(fake_scores, dtype=float)
    if len(fake_scores) == 0:
        raise ValueError("need at least one fake")
    return float(np.mean(fake_scores <= threshold))
