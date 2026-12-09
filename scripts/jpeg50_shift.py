"""JPEG 50 anomaly: how far does JPEG 50 move each image's score, in both damage orders?

    uv run python scripts/jpeg50_shift.py \
        --platform <dec5>/results/50k <dec5>/results/500k <dec7>/results/base_lr5e5 \
        --input <dec5>/results/input_order <dec7>/results/base_lr5e5_input_order \
        --data <dec5>/manifests/data

<dec5> and <dec7> are the Drive folders cv-proj-results-dec5 and cv-proj-results-dec7.

Why. In platform order (damage on the full-size original, then the resize to
256) JPEG 50 scores at or above clean in most cells. This script reads the
saved scores and reports, per class and per shrink factor of the original, the
mean of an image's JPEG 50 score minus its clean score. A positive shift is
toward "fake". It does the same for input order (damage on the 256 crop).

If the resize removes the damage, the platform-order shift goes to zero as the
shrink factor grows. If the two classes shift by the same amount, AUROC does
not move.

Output, in --out. `shift_by_bin.csv` (one row per ladder, model, test set, class
and shrink bin, for each order), `shift_by_class.csv`, and `cells.csv`: per
order, ladder, model and test set, the mean shift of the reals and of the
fakes, their gap (fakes minus reals) and the change in AUROC from clean to
JPEG 50 (mean of the seeds). Base trained at learning rate 5e-5 is kept apart
from the ladder's first Base as model `base-lr5e5`.

Needs the clean manifests of the two test sets (under --data, at
v2/<test set>/manifest_clean.parquet) and results folders written by
scripts/score_v2.py (--platform) and scripts/score_input_order.py (--input).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CROP = 256
EDGES = [0, 1.5, 2, 3, 6, np.inf]
# Each test set's clean manifest, relative to the data folder.
TEST_SETS = {
    "commfor_eval": "v2/commfor_eval/manifest_clean.parquet",
    "openfake": "v2/openfake/manifest_clean.parquet",
}


def shrink_bins(data="data"):
    """The shrink-factor bin of every test image, keyed by test set and id."""
    parts = []
    for test_set, path in TEST_SETS.items():
        manifest = pd.read_parquet(Path(data) / path)
        shrink = manifest[["width", "height"]].min(axis=1) / CROP
        bins = pd.cut(shrink, EDGES, right=False).astype(str)
        parts.append(pd.DataFrame({"test_set": test_set, "id": manifest["id"], "bin": bins}))
    return pd.concat(parts, ignore_index=True)


def shifts(results_dir, bins):
    """One row per (run, test image): its JPEG 50 score minus its clean score."""
    scores = pd.read_parquet(Path(results_dir) / "scores.parquet")
    scores = scores[scores["test_set"].isin(TEST_SETS) & scores["condition"].isin(["clean", "jpeg50"])]
    wide = scores.pivot(index=["run_id", "test_set", "id", "label"], columns="condition", values="score")
    wide = wide.assign(shift=wide["jpeg50"] - wide["clean"]).reset_index()
    info = pd.read_parquet(Path(results_dir) / "results.parquet").drop_duplicates("run_id").set_index("run_id")
    wide = wide.assign(model=wide["run_id"].map(info["model"]) + np.where(wide["run_id"].str.contains("lr5e5"), "-lr5e5", ""))
    return wide.merge(bins, on=["test_set", "id"], validate="many_to_one")


def auroc_changes(results_dir):
    """Per run and test set: AUROC under JPEG 50 minus clean AUROC."""
    results = pd.read_parquet(Path(results_dir) / "results.parquet")
    wide = results[results["condition"].isin(["clean", "jpeg50"])].pivot(
        index=["run_id", "model", "test_set"], columns="condition", values="auroc"
    ).reset_index()  # fmt: skip
    wide["model"] = wide["model"] + np.where(wide["run_id"].str.contains("lr5e5"), "-lr5e5", "")
    return wide.assign(auroc_change=wide["jpeg50"] - wide["clean"])[["run_id", "model", "test_set", "auroc_change"]]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--platform", nargs="+", required=True, help="results folders scored in platform order")
    p.add_argument("--input", nargs="+", required=True, help="results folders scored in input order")
    p.add_argument("--data", default="data", help="folder that holds v2/<test set>/manifest_clean.parquet")
    p.add_argument("--out", default="outputs/jpeg50-shift")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bins = shrink_bins(args.data)
    rows = pd.concat(
        [shifts(folder, bins).assign(order=order) for order, folders in (("platform", args.platform), ("input", args.input)) for folder in folders],
        ignore_index=True,
    )  # fmt: skip
    # A 500K run's id holds "big500k"; every other scored run was trained on the 50K set.
    rows["ladder"] = np.where(rows["run_id"].str.contains("big500k"), "500K", "50K")

    key = ["order", "ladder", "model", "test_set", "label"]
    by_bin = rows.groupby([*key, "bin"])["shift"].agg(n="size", mean_shift="mean").reset_index()
    by_bin.to_csv(out / "shift_by_bin.csv", index=False)
    by_class = rows.groupby(key)["shift"].agg(n="size", mean_shift="mean").reset_index()
    by_class.to_csv(out / "shift_by_class.csv", index=False)

    cell = ["order", "ladder", "model", "test_set"]
    shift = by_class.pivot(index=cell, columns="label", values="mean_shift").rename(columns={0: "real_shift", 1: "fake_shift"})
    shift["gap"] = shift["fake_shift"] - shift["real_shift"]
    changes = pd.concat(
        [auroc_changes(folder).assign(order=order) for order, folders in (("platform", args.platform), ("input", args.input)) for folder in folders],
        ignore_index=True,
    )  # fmt: skip
    changes["ladder"] = np.where(changes["run_id"].str.contains("big500k"), "500K", "50K")
    change = changes.groupby(cell)["auroc_change"].agg(auroc_change="mean", seeds="size")
    change.join(shift, how="left").reset_index().to_csv(out / "cells.csv", index=False)

    pooled = ["order", "ladder", "test_set", "label"]
    print("Mean score shift, JPEG 50 minus clean, by shrink factor of the original (all models)")
    print(rows.groupby([*pooled, "bin"])["shift"].mean().unstack("bin").round(2).to_string())
    print("\nMean score shift by class (0 real, 1 fake)")
    print(rows.groupby(pooled)["shift"].mean().unstack("label").round(2).to_string())
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
