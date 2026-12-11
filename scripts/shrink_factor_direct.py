"""Shrink-factor check, direct test: the same images at four shrink factors.

    uv run python scripts/shrink_factor_direct.py --out outputs/shrink-factor

Why. scripts/shrink_factor_saved_scores.py compares images that differ in shrink
factor and in everything else. Here the image is held fixed.
scripts/shrink_factor_variants.py cuts 2,000 large Eval originals at shrink
factors 1, 2, 4 and 8, and scripts/score_v2.py scores every run on each
(`experiment_results/results_v2_shrink/k<k>`). This script reads those scores.

For every run and class it reports, per shrink factor, the share of images
called fake (score above the run's practice threshold) and the mean score.
The spread is the largest share minus the smallest over the four factors, in
points. Under 5 points means the run's calls do not move with shrink factor.

Limit. A smaller factor also shows less of the scene and keeps more of the
shared JPEG pass, so a spread here is an upper bound on the effect of shrink
factor alone.

Output. In --out: `direct_by_factor.csv` (one row per run, class and factor)
and `direct_spread.csv` (one row per run and class).

Thresholds come from the results folders that hold each run's practice
scores, given with --thresholds.
"""

import argparse
from pathlib import Path

import pandas as pd

FACTORS = [1, 2, 4, 8]


def thresholds(results_dirs):
    """The practice threshold, model, seed and ladder name of every run in the results folders."""
    parts = []
    for item in results_dirs:
        ladder, folder = item.split("=", 1)
        results = pd.read_parquet(Path(folder) / "results.parquet")
        parts.append(results.drop_duplicates("run_id")[["run_id", "model", "seed", "threshold"]].assign(ladder=ladder))
    runs = pd.concat(parts, ignore_index=True)
    if runs["run_id"].duplicated().any():
        raise ValueError("a run is in more than one results folder")
    return runs.set_index("run_id")


def by_factor(shrink_dir, runs):
    """Share called fake and mean score per run, class and shrink factor."""
    parts = []
    for k in FACTORS:
        scores = pd.read_parquet(Path(shrink_dir) / f"k{k}" / "scores.parquet")
        scores = scores[scores["condition"] == "clean"]
        missing = sorted(set(scores["run_id"]) - set(runs.index))
        if missing:
            raise ValueError(f"no threshold for {missing}")
        scores = scores.join(runs, on="run_id")
        if scores["threshold"].isna().any():
            raise ValueError("a run has an empty threshold")
        scores = scores.assign(factor=k, called_fake=scores["score"] > scores["threshold"])
        key = ["ladder", "model", "seed", "run_id", "label", "factor"]
        parts.append(
            scores.groupby(key).agg(n=("score", "size"), share=("called_fake", "mean"), mean_score=("score", "mean"))
        )
    return pd.concat(parts).reset_index()


def spread(table):
    """Largest minus smallest share called fake over the factors, in points, per run and class."""
    key = ["ladder", "model", "seed", "run_id", "label"]
    wide = (100 * table.pivot_table(index=key, columns="factor", values="share")).rename(columns=lambda k: f"k{k}")
    return wide.assign(spread=wide.max(axis=1) - wide.min(axis=1)).reset_index()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shrink-results", default="experiment_results/results_v2_shrink")
    p.add_argument(
        "--thresholds",
        nargs="+",
        default=["50K=experiment_results/results_v2", "500K=experiment_results/results_v2_pilot", "Base 5e-5=experiment_results/results_v2_basefix"],
        help="name=folder for each results folder with practice thresholds",
    )
    p.add_argument("--out", default="outputs/shrink-factor")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = by_factor(args.shrink_results, thresholds(args.thresholds))
    table.to_csv(out / "direct_by_factor.csv", index=False)
    spreads = spread(table)
    spreads.to_csv(out / "direct_spread.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    for label, name in [(0, "reals"), (1, "fakes")]:
        print(f"\nShare of {name} called fake at each shrink factor, in points")
        print(spreads[spreads["label"] == label].drop(columns="label").round(1).to_string(index=False))
    passed = (spreads["spread"] < 5).groupby(spreads["label"]).agg(["sum", "size"])
    print("\nRuns with a spread under 5 points (label 0 = real, 1 = fake):")
    print(passed.rename(columns={"sum": "under 5", "size": "runs"}).to_string())


if __name__ == "__main__":
    main()
