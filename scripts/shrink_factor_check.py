"""V3, first part: is shrink factor a shortcut? From the manifests and saved scores alone.

    uv run python scripts/shrink_factor_check.py --drive data/drive-dec5

Shrink factor is the short side of the original divided by 256, which is how much
the rebuild shrinks an image before it takes the 256 crop.

Two checks, each against the acceptance line in docs/plan.md (V3):

1. Label from shrink factor alone. A gradient-boosted tree on the one column, fit
   on the train rows of the 50K training manifest and scored on its practice rows.
   Passes if AUROC is under 0.6. The 500K manifest has no width or height, so it
   cannot be checked. The raw AUROC of the column (either direction) is printed
   for every manifest, test sets included, as context.
2. Score against shrink factor within each class. For every run and test set, the
   clean-condition images are put in fixed shrink-factor bins within each class,
   and the share called fake at the run's practice threshold is computed per bin.
   Fixed bins keep the exact factors 2 and 4, where most fakes sit, inside one bin;
   quartiles would split those ties in id order, which follows generator. Bins
   under MIN_N images are left out. Passes if the share moves under 5 points
   (max minus min) across bins, in every class, run and test set.
3. Whole-number shrink factors. Every fake in the 50K training set has a short side
   of 256, 512 or 1024, so its shrink factor is a whole number, while about half the
   reals do not. A 2x or 4x downscale may leave a different resampling texture from
   a 2.37x one. The check compares the share called fake for whole-number and
   fractional shrink within each class, and within each real source of Eval, so a
   difference cannot come from one source being all whole-number.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from aigi.metrics import auroc, bootstrap_auroc

CROP = 256
MANIFESTS = {
    "practice": "manifests/data/v2/commfor_small/manifest_clean.parquet",
    "commfor_eval": "manifests/data/v2/commfor_eval/manifest_clean.parquet",
    "openfake": "manifests/data/v2/openfake/manifest_clean.parquet",
}
LADDERS = ["50k", "500k"]
BINS = [0, 1.5, 2.5, 4.5, np.inf]
BIN_NAMES = ["<1.5", "1.5-2.5", "2.5-4.5", ">=4.5"]
MIN_N = 100
AUROC_LIMIT = 0.6
SHARE_LIMIT = 0.05


def shrink_factor(manifest):
    return manifest[["width", "height"]].min(axis=1) / CROP


def label_from_shrink(manifest, seed=0):
    """AUROC of a tree on shrink factor alone: fit on train, scored on practice."""
    x = shrink_factor(manifest).to_frame("shrink")
    y = manifest["label"].to_numpy()
    practice = (manifest["split"] == "practice").to_numpy()
    model = HistGradientBoostingClassifier(random_state=seed).fit(x[~practice], y[~practice])
    scores = model.predict_proba(x[practice])[:, 1]
    low, high = bootstrap_auroc(y[practice], scores)
    return auroc(y[practice], scores), low, high


def raw_auroc(manifest):
    """AUROC of shrink factor used directly as a score, taken in whichever direction is above 0.5."""
    a = auroc(manifest["label"].to_numpy(), shrink_factor(manifest).to_numpy())
    return max(a, 1 - a)


def is_whole(shrink):
    return (shrink == shrink.round()) & (shrink >= 1)


def source_of(name, manifest):
    """The source an image is compared within. Eval pairs each generator with one real
    source and stores it on reals and fakes alike. OpenFake's reals come from two
    sources (ImageNet, DOCCI) named in `generator`. Everything else is one pool."""
    if "real_source" in manifest:
        return manifest["real_source"]
    if name == "openfake":
        return manifest["generator"].where(manifest["label"] == 0, "all")
    return pd.Series("all", index=manifest.index)


def share_by_bin(scored, by_source):
    """Share called fake per shrink-factor bin, within each class (and source). Bins under MIN_N are dropped."""
    bins = pd.cut(scored["shrink"], BINS, labels=BIN_NAMES, right=False).rename("bin")
    source = scored["source"] if by_source else pd.Series("all", index=scored.index, name="source")
    table = scored["called_fake"].groupby([scored["label"], source, bins], observed=True).agg(["size", "mean"])
    table.columns = ["n", "share_fake"]
    table = table.reset_index()
    return table[table["n"] >= MIN_N]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--drive", default="data/drive-dec5", help="unzipped cv-proj-results-dec5 folder")
    p.add_argument("--out", default="results_v3")
    args = p.parse_args()
    drive, out = Path(args.drive), Path(args.out)
    out.mkdir(exist_ok=True)

    manifests = {name: pd.read_parquet(drive / path) for name, path in MANIFESTS.items()}

    print("1. Label from shrink factor alone")
    train = manifests["practice"]
    value, low, high = label_from_shrink(train)
    verdict = "pass" if high < AUROC_LIMIT else ("fail" if value >= AUROC_LIMIT else "unclear")
    print(
        f"   50K training set, tree, practice rows: {value:.3f} [{low:.3f}, {high:.3f}]  {verdict} (limit {AUROC_LIMIT})"
    )
    for name, m in manifests.items():
        med = m.assign(s=shrink_factor(m)).groupby("label")["s"].median()
        whole = is_whole(shrink_factor(m)).groupby(m["label"]).mean()
        print(
            f"   {name:<13} raw AUROC {raw_auroc(m):.3f}   median shrink real {med[0]:.2f}, fake {med[1]:.2f}"
            f"   whole-number share real {whole[0]:.0%}, fake {whole[1]:.0%}"
        )

    print("\n2. Share called fake across shrink-factor bins, clean condition")
    shrink = pd.concat(
        [
            m[["id"]].assign(test_set=name, shrink=shrink_factor(m), source=source_of(name, m))
            for name, m in manifests.items()
        ]
    )
    shrink["whole"] = is_whole(shrink["shrink"])
    bin_tables, whole_tables = [], []
    for ladder in LADDERS:
        scores = pd.read_parquet(drive / f"results/{ladder}/scores.parquet")
        scores = scores[scores["condition"] == "clean"]
        results = pd.read_parquet(drive / f"results/{ladder}/results.parquet")
        thresholds = results[results["condition"] == "clean"].groupby("run_id")["threshold"].first()
        scored = scores.merge(shrink, on=["test_set", "id"], how="left", validate="many_to_one")
        missing = scored["shrink"].isna().sum()
        if missing:
            raise SystemExit(f"{ladder}: {missing} scored ids have no manifest row")
        scored["called_fake"] = scored["score"] > scored["run_id"].map(thresholds)
        for (run_id, test_set), group in scored.groupby(["run_id", "test_set"]):
            for by_source in (False, True):
                table = share_by_bin(group, by_source)
                view = "within source" if by_source else "pooled"
                bin_tables.append(table.assign(ladder=ladder, run_id=run_id, test_set=test_set, view=view))
        keys = ["run_id", "test_set", "label", "source", "whole"]
        whole = scored.groupby(keys)["called_fake"].agg(["size", "mean"]).reset_index()
        whole_tables.append(whole.assign(ladder=ladder))
    bins = pd.concat(bin_tables, ignore_index=True)
    bins.to_csv(out / "share_by_bin.csv", index=False)

    # A source whose images all fall in one bin has no spread to measure.
    spread = (
        bins.groupby(["view", "ladder", "run_id", "test_set", "label", "source"])["share_fake"]
        .agg(lambda v: v.max() - v.min() if len(v) > 1 else np.nan)
        .rename("spread")
        .dropna()
        .reset_index()
    )
    spread.to_csv(out / "spread.csv", index=False)
    by_cell = spread.groupby(["view", "test_set", "label", "source"])["spread"]
    summary = by_cell.agg(["min", "median", "max"])
    summary["runs_over_limit"] = by_cell.apply(lambda v: int((v >= SHARE_LIMIT).sum()))
    summary["runs"] = by_cell.size()
    print(summary.round(3).to_string())
    for view, cells in spread.groupby("view"):
        n_over = int((cells["spread"] >= SHARE_LIMIT).sum())
        print(f"   {view}: {n_over} of {len(cells)} cells move {SHARE_LIMIT:.0%} or more")
    curve = bins.groupby(["view", "test_set", "label", "source", "bin"], observed=True).agg(
        n=("n", "first"), share_fake=("share_fake", "mean")
    )
    print("\n   Mean share called fake per bin, over all runs")
    print(curve.round(3).to_string())

    print("\n3. Share called fake, whole-number against fractional shrink, mean over runs (Eval: paired real source)")
    whole = pd.concat(whole_tables, ignore_index=True)
    whole.to_csv(out / "share_by_whole.csv", index=False)
    table = whole.pivot_table(
        index=["test_set", "label", "source"],
        columns="whole",
        values=["size", "mean"],
        aggfunc={"size": "first", "mean": "mean"},
    )
    table.columns = [f"{'n' if a == 'size' else 'share'}_{'whole' if b else 'fractional'}" for a, b in table.columns]
    table = table.dropna()
    table = table[(table["n_whole"] >= MIN_N) & (table["n_fractional"] >= MIN_N)]
    table["difference"] = table["share_whole"] - table["share_fractional"]
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
