"""Fill the `threshold`, `fpr` and `fnr` columns of results.parquet from the saved scores.

    uv run python scripts/fill_thresholds.py [--results-dir results]

`aigi.evaluate` leaves these three columns empty. They need no model, only
`scores.parquet`, so this script computes them afterwards.

The rule is the roadmap's. Each run gets one threshold: the score that 5% of
the real images in the practice split exceed, with no damage applied. An image
is called fake when its score is above the run's threshold. Then, for every
test set and condition that run was scored on:

    fpr   the share of real images called fake
    fnr   the share of fake images called real

A run with no clean practice scores in --results-dir keeps empty columns.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aigi.metrics import fixed_fpr_threshold

TARGET_FPR = 0.05
KEY = ["run_id", "test_set", "condition"]


def thresholds(scores):
    """One threshold per run, via aigi.metrics.fixed_fpr_threshold on its clean practice scores."""
    clean = scores[(scores["test_set"] == "practice") & (scores["condition"] == "clean")]
    if clean.empty:
        return pd.Series(dtype=float, name="threshold")
    return (
        clean.groupby("run_id")
        .apply(lambda g: fixed_fpr_threshold(g["label"], g["score"], TARGET_FPR), include_groups=False)
        .rename("threshold")
    )


def error_rates(scores, threshold):
    """`fpr` and `fnr` per (run, test set, condition), each run at its own threshold."""
    scores = scores.join(threshold, on="run_id", how="inner")
    called_fake = scores["score"] > scores["threshold"]
    is_fake = scores["label"] == 1
    scores = scores.assign(
        fpr=np.where(~is_fake, called_fake, np.nan),  # defined on the reals only
        fnr=np.where(is_fake, ~called_fake, np.nan),  # defined on the fakes only
    )
    return scores.groupby(KEY)[["threshold", "fpr", "fnr"]].mean()  # the mean skips the empty cells


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results")
    args = p.parse_args()

    out = Path(args.results_dir)
    scores = pd.read_parquet(out / "scores.parquet")
    results = pd.read_parquet(out / "results.parquet")
    rates = error_rates(scores, thresholds(scores))

    filled = results.drop(columns=["threshold", "fpr", "fnr"]).join(rates, on=KEY)
    filled = filled[results.columns]
    # Written under a temporary name first, so results.parquet is never left half written.
    unfinished = out / "results.tmp"
    filled.to_parquet(unfinished, index=False)
    unfinished.replace(out / "results.parquet")

    n_empty = int(filled["threshold"].isna().sum())
    print(f"{len(filled) - n_empty} of {len(filled)} rows filled in {out / 'results.parquet'}")
    check = filled[(filled["test_set"] == "practice") & (filled["condition"] == "clean")]
    print(f"clean practice fpr, which should be {TARGET_FPR}: {check['fpr'].min():.3f} to {check['fpr'].max():.3f}")


if __name__ == "__main__":
    main()
