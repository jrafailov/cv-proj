"""Shrink-factor check: can the label be read from how much an image was shrunk?

    uv run python scripts/shrink_factor_saved_scores.py --out outputs/shrink-factor

Why. The rebuilt data resizes every original so its short side is 256 before
the crop. An original's shrink factor is its short side divided by 256. If
real and fake originals come in different sizes, a model can learn the amount
of shrinking in place of the content. This script reads only manifests and
saved scores. It trains nothing on images.

Part 1, the cue in the data. A gradient-boosted tree is fit on the shrink
factor alone, on the train rows of a training manifest. Its AUROC is reported
on that manifest's practice rows and on each test set. Under 0.6 on the
practice rows means the training set does not offer the cue.

Part 2, the cue in the models. For every scored run and test set, within each
class, the share of clean images called fake (score above the run's practice
threshold) is taken per shrink-factor bin. The spread is the largest share
minus the smallest over bins with at least `--min-rows` images. A spread
under 5 points means the model's calls do not move with shrink factor.

Real sources differ in image size, so a spread over all reals mixes source
with shrink factor. The same table is therefore also made for the reals of
each source alone. A source is the manifest's `real_source`, or its
`generator` where it has no such column.

Output. In --out: `cue_in_data.csv`, `called_fake_by_bin.csv`, `spread.csv`,
and for the reals `called_fake_by_source.csv` (one row per source),
`called_fake_by_source_bin.csv` and `spread_within_source.csv`.

Needs the manifests of the two training sets and the two test sets,
`data/commfor_small/index.parquet` for the sizes of the 500K originals, and
the results folders of scripts/score_v2.py.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from aigi.metrics import auroc

CROP = 256
EDGES = [0, 1, 1.5, 2, 3, 4, 6, np.inf]
TRAIN_SETS = {
    "50K": "data/v2/commfor_small/manifest_clean.parquet",
    "500K": "data/v2_500k/manifest_clean.parquet",
}
TEST_SETS = {
    "commfor_eval": "data/v2/commfor_eval/manifest_clean.parquet",
    "openfake": "data/v2/openfake/manifest_clean.parquet",
}


def with_shrink(manifest, index):
    """The manifest with a `shrink` column. Sizes missing from the manifest come from the index."""
    if "width" not in manifest.columns:
        manifest = manifest.merge(index[["id", "width", "height"]], on="id", how="left", validate="one_to_one")
    if manifest[["width", "height"]].isna().any().any():
        raise ValueError("some rows have no original size")
    return manifest.assign(shrink=manifest[["width", "height"]].min(axis=1) / CROP)


def cue_in_data(train_sets, test_sets, seed):
    """AUROC of a classifier that sees the shrink factor only, one row per (training set, scored set)."""
    rows = []
    for train_name, train in train_sets.items():
        is_practice = train["split"] == "practice"
        model = HistGradientBoostingClassifier(random_state=seed)
        model.fit(train.loc[~is_practice, ["shrink"]], train.loc[~is_practice, "label"])
        scored = {"practice": train[is_practice], **test_sets}
        for name, rows_scored in scored.items():
            scores = model.predict_proba(rows_scored[["shrink"]])[:, 1]
            rows.append(
                {
                    "fit_on": train_name,
                    "scored_on": name,
                    "n": len(rows_scored),
                    "auroc": auroc(rows_scored["label"].to_numpy(), scores),
                }
            )
    return pd.DataFrame(rows)


def calls(results_dir, test_sets):
    """One row per (run, clean test image): its class, source, shrink bin and whether it is called fake."""
    results = pd.read_parquet(Path(results_dir) / "results.parquet")
    threshold = results.groupby("run_id")["threshold"].first()
    scores = pd.read_parquet(Path(results_dir) / "scores.parquet")
    scores = scores[(scores["condition"] == "clean") & scores["test_set"].isin(test_sets)]
    parts = []
    for name, manifest in test_sets.items():
        source = manifest["real_source"] if "real_source" in manifest.columns else manifest["generator"]
        described = manifest[["id", "shrink"]].assign(source=source)
        one = scores[scores["test_set"] == name].merge(described, on="id", validate="many_to_one")
        parts.append(
            one.assign(
                bin=pd.cut(one["shrink"], EDGES, right=False).astype(str),
                called_fake=one["score"] > one["run_id"].map(threshold),
            )
        )
    info = results.drop_duplicates("run_id").set_index("run_id")[["model", "seed"]]
    return pd.concat(parts, ignore_index=True).join(info, on="run_id")


def share_called_fake(rows, by):
    """Number of images and share called fake per run and per the columns in `by`."""
    key = ["ladder", "model", "seed", "run_id", "test_set", "label", *by]
    return rows.groupby(key)["called_fake"].agg(n="size", share="mean").reset_index()


def spread(by_bin, min_rows):
    """Largest minus smallest share called fake over the bins with enough rows, in points."""
    kept = by_bin[by_bin["n"] >= min_rows]
    key = [column for column in by_bin.columns if column not in ("seed", "bin", "n", "share")]
    grouped = kept.groupby(key)["share"]
    table = (100 * grouped.agg(low="min", high="max")).assign(bins=grouped.size())
    return table.assign(spread=table["high"] - table["low"]).reset_index()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="data/commfor_small/index.parquet")
    p.add_argument("--results", nargs="+", default=["50K=experiment_results/results_v2", "500K=experiment_results/results_v2_pilot"],
                   help="ladder=folder pairs of scripts/score_v2.py results")  # fmt: skip
    p.add_argument("--out", default="outputs/shrink-factor")
    p.add_argument("--min-rows", type=int, default=200, help="a bin with fewer images is left out of the spread")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = pd.read_parquet(args.index)
    train_sets = {name: with_shrink(pd.read_parquet(path), index) for name, path in TRAIN_SETS.items()}
    test_sets = {name: with_shrink(pd.read_parquet(path), index) for name, path in TEST_SETS.items()}

    cue = cue_in_data(train_sets, test_sets, args.seed)
    cue.to_csv(out / "cue_in_data.csv", index=False)
    print("AUROC of the label from the shrink factor alone")
    print(cue.round(3).to_string(index=False))

    ladders = dict(pair.split("=", 1) for pair in args.results)
    rows = pd.concat(
        [calls(folder, test_sets).assign(ladder=ladder) for ladder, folder in ladders.items()], ignore_index=True
    )
    by_bin = share_called_fake(rows, ["bin"])
    by_bin.to_csv(out / "called_fake_by_bin.csv", index=False)
    spreads = spread(by_bin, args.min_rows)
    spreads.to_csv(out / "spread.csv", index=False)
    print(f"\nSpread of the share called fake across shrink bins, in points (bins of {args.min_rows}+ images)")
    summary = spreads.groupby(["ladder", "model", "test_set", "label"])["spread"].agg(["min", "mean", "max"])
    print(summary.round(1).to_string())

    reals = rows[rows["label"] == 0]
    by_source = share_called_fake(reals, ["source"])
    by_source.to_csv(out / "called_fake_by_source.csv", index=False)
    print("\nReals called fake by source, in percent, mean of the seeds")
    means = 100 * by_source.groupby(["ladder", "model", "test_set", "source"])["share"].mean()
    print(means.unstack(["test_set", "source"]).round(0).to_string())

    by_source_bin = share_called_fake(reals, ["source", "bin"])
    by_source_bin.to_csv(out / "called_fake_by_source_bin.csv", index=False)
    within = spread(by_source_bin, args.min_rows)
    within = within[within["bins"] >= 2]
    within.to_csv(out / "spread_within_source.csv", index=False)
    print("\nThe same spread within one source of reals, in points (sources with 2+ such bins)")
    summary = within.groupby(["ladder", "model", "test_set", "source"])["spread"].agg(["min", "mean", "max"])
    print(summary.round(1).to_string())
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
