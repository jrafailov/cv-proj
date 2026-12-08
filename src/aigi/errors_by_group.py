"""V7: errors by group, per model, on every test set.

    uv run python -m aigi.errors_by_group \
        --manifest practice=data/commfor/manifest.parquet \
        --manifest eval=data/eval/manifest.parquet \
        --manifest openfake=data/openfake/manifest.parquet

For each real source: the false-positive rate at the practice threshold.
For each generator: the false-negative rate at that threshold, and the AUROC
against every real in that test set. AUROC needs both classes, so it is never
computed for a real source alone.

The threshold is set per run, at a target false-positive rate on that run's
own practice/clean scores (the roadmap's "practice threshold"), then applied
to every other test set and condition for that run.

Reads results/scores.parquet (one row per run, test set, condition and
image, from aigi.evaluate). Writes results/errors_by_group.csv and prints it.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aigi.metrics import auroc, fixed_fpr_threshold, fnr_at_threshold, fpr_at_threshold

DEFAULTS = {
    "scores": "results/scores.parquet",
    "group_col": "generator",
    "target_fpr": 0.05,
    "out": "results/errors_by_group.csv",
}


def group_error_table(df: pd.DataFrame, threshold: float, group_col: str = "generator") -> pd.DataFrame:
    """One row per real source (fpr) and one row per generator (fnr, auroc against every real here)."""
    reals = df[df["label"] == 0]
    fakes = df[df["label"] == 1]
    rows = []
    for name, g in reals.groupby(group_col):
        rows.append(
            {
                "group": name,
                "kind": "real_source",
                "n": len(g),
                "fpr": fpr_at_threshold(g["score"], threshold),
                "fnr": np.nan,
                "auroc": np.nan,
            }
        )
    for name, g in fakes.groupby(group_col):
        combined = pd.concat([g, reals])
        rows.append(
            {
                "group": name,
                "kind": "generator",
                "n": len(g),
                "fpr": np.nan,
                "fnr": fnr_at_threshold(g["score"], threshold),
                "auroc": auroc(combined["label"], combined["score"]),
            }
        )
    return pd.DataFrame(rows)


def practice_threshold(scores_df: pd.DataFrame, run_id: str, target_fpr: float = 0.05) -> float:
    practice = scores_df[
        (scores_df["run_id"] == run_id)
        & (scores_df["test_set"] == "practice")
        & (scores_df["condition"] == "clean")
    ]
    if practice.empty:
        raise ValueError(f"no practice/clean scores for run {run_id!r}, can't set its threshold")
    return fixed_fpr_threshold(practice["label"], practice["score"], target_fpr)


def build_report(
    scores_df: pd.DataFrame,
    manifests: dict,
    group_col: str = "generator",
    target_fpr: float = 0.05,
) -> pd.DataFrame:
    """manifests maps test_set name to a frame with at least `id` and `group_col`."""
    tables = []
    for run_id in scores_df["run_id"].unique():
        threshold = practice_threshold(scores_df, run_id, target_fpr)
        run_scores = scores_df[scores_df["run_id"] == run_id]
        for (test_set, condition), g in run_scores.groupby(["test_set", "condition"]):
            if test_set not in manifests:
                continue
            merged = g.merge(manifests[test_set][["id", group_col]], on="id", how="left")
            missing = int(merged[group_col].isna().sum())
            if missing:
                raise ValueError(f"{missing} ids in {test_set}/{condition} have no {group_col!r} in the manifest")
            table = group_error_table(merged, threshold, group_col)
            table.insert(0, "run_id", run_id)
            table.insert(1, "test_set", test_set)
            table.insert(2, "condition", condition)
            table.insert(3, "threshold", threshold)
            tables.append(table)
    if not tables:
        raise ValueError("no (run, test_set, condition) rows matched the given manifests")
    return pd.concat(tables, ignore_index=True)


def main(argv=None) -> pd.DataFrame:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scores", default=DEFAULTS["scores"])
    p.add_argument(
        "--manifest",
        action="append",
        default=[],
        metavar="TEST_SET=PATH",
        help="repeatable, e.g. --manifest eval=data/eval/manifest.parquet",
    )
    p.add_argument("--group-col", default=DEFAULTS["group_col"])
    p.add_argument("--target-fpr", type=float, default=DEFAULTS["target_fpr"])
    p.add_argument("--out", default=DEFAULTS["out"])
    args = p.parse_args(argv)

    if not args.manifest:
        p.error("at least one --manifest TEST_SET=PATH is required")

    scores_df = pd.read_parquet(args.scores)
    manifests = {}
    for item in args.manifest:
        test_set, path = item.split("=", 1)
        manifests[test_set] = pd.read_parquet(path)[["id", args.group_col]]

    report = build_report(scores_df, manifests, args.group_col, args.target_fpr)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)
    print(report.to_string(index=False))
    return report


if __name__ == "__main__":
    main()
