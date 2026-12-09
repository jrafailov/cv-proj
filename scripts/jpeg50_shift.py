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

Output, in --out. `summary.csv` holds every count and range the written answer
(docs/v4-jpeg50-anomaly.md) states, once per Base that was scored: the results
folders hold Base at learning rate 1e-4 (model `base`) beside Base at 5e-5
(`base-lr5e5`), and a ladder is Atto, Pico and Nano with one of the two, so 24
cells per order. `bin_sources.csv` counts the test images of each real source
and generator in each shrink bin. `shift_by_bin.csv` (one row per ladder, model, test set, class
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


SMALL = ["atto", "pico", "nano"]
TESTS = ["commfor_eval", "openfake"]


def summarize(cells, by_bin, base):
    """The counts and ranges the written answer states, for the ladder whose Base is model `base`.

    The results folders hold two Bases per training size: `base` (learning rate 1e-4) and
    `base-lr5e5`. A ladder is Atto, Pico and Nano with one of them, so each ladder has 24 cells
    per order (4 models, 2 training sizes, 3 test sets) however many Bases were scored.
    """
    ladder = cells[cells["model"].isin([*SMALL, base])]
    platform, in_order = ladder[ladder["order"] == "platform"], ladder[ladder["order"] == "input"]
    test, practice = platform[platform["test_set"].isin(TESTS)], platform[platform["test_set"] == "practice"]
    small, big = test[test["model"].isin(SMALL)], test[test["model"] == base]
    in_test = in_order[in_order["test_set"].isin(TESTS)]

    def pooled(test_set, size, label, bin_name):  # mean shift over the ladder's images in one bin
        rows = by_bin[(by_bin["order"] == "platform") & (by_bin["test_set"] == test_set) & (by_bin["ladder"] == size)
                      & (by_bin["label"] == label) & (by_bin["bin"] == bin_name) & by_bin["model"].isin([*SMALL, base])]  # fmt: skip
        return (rows["mean_shift"] * rows["n"]).sum() / rows["n"].sum() if len(rows) else float("nan")

    facts = {
        "platform: cells": len(platform),
        "platform: cells at or above clean": int((platform["auroc_change"] >= 0).sum()),
        "platform, practice: largest absolute AUROC change": practice["auroc_change"].abs().max(),
        "platform, test sets: cells": len(test),
        "platform, test sets: cells at or above clean": int((test["auroc_change"] >= 0).sum()),
        "platform, test sets: lowest AUROC change": test["auroc_change"].min(),
        "platform, test sets: highest AUROC change": test["auroc_change"].max(),
        "platform, test sets: cells that move by 0.010 or more": int((test["auroc_change"].abs() >= 0.010).sum()),
        "platform, test sets: small-model cells at or above clean": f"{int((small['auroc_change'] >= 0).sum())} of {len(small)}",
        "platform, test sets: Base cells at or above clean": f"{int((big['auroc_change'] >= 0).sum())} of {len(big)}",
        "platform, 50K ladder: cells at or above clean": f"{int((platform[platform['ladder'] == '50K']['auroc_change'] >= 0).sum())} of {int((platform['ladder'] == '50K').sum())}",
        "platform, test sets: cells where reals move toward real": int((test["real_shift"] < 0).sum()),
        "platform, test sets: cells where reals do not": "; ".join(f"{r.model} {r.ladder} {r.test_set}" for r in test[test["real_shift"] >= 0].itertuples()),
        "platform, test sets: lowest real shift": test["real_shift"].min(),
        "platform, test sets: highest real shift": test["real_shift"].max(),
        "platform, test sets: lowest fake shift": test["fake_shift"].min(),
        "platform, test sets: highest fake shift": test["fake_shift"].max(),
        "platform, test sets: cells where the AUROC change has the sign of the gap": int((np.sign(test["auroc_change"]) == np.sign(test["gap"])).sum()),
        "platform, test sets: correlation of AUROC change and gap": test["auroc_change"].corr(test["gap"]),
        "input: cells": len(in_order),
        "input: cells where AUROC falls": int((in_order["auroc_change"] < 0).sum()),
        "input: smallest fall": (-in_order["auroc_change"]).min(),
        "input: largest fall": (-in_order["auroc_change"]).max(),
        "input, test sets: lowest real shift": in_test["real_shift"].min(),
        "input, test sets: highest real shift": in_test["real_shift"].max(),
    }  # fmt: skip
    for bin_name in sorted(by_bin["bin"].unique(), key=lambda b: float(b.strip("[)").split(",")[0])):
        facts[f"platform, Eval reals, 500K, shrink {bin_name}: mean shift"] = pooled("commfor_eval", "500K", 0, bin_name)
    first = min(by_bin["bin"].unique(), key=lambda b: float(b.strip("[)").split(",")[0]))
    facts[f"platform, Eval fakes, 500K, shrink {first}: mean shift"] = pooled("commfor_eval", "500K", 1, first)
    facts[f"platform, Eval fakes, 50K, shrink {first}: mean shift"] = pooled("commfor_eval", "50K", 1, first)
    return pd.DataFrame({"base": base, "quantity": list(facts), "value": list(facts.values())})


def bin_sources(data="data"):
    """How many test images of each source (reals) or generator (fakes) fall in each shrink bin."""
    parts = []
    for test_set, path in TEST_SETS.items():
        manifest = pd.read_parquet(Path(data) / path)
        shrink = manifest[["width", "height"]].min(axis=1) / CROP
        real_group = manifest["real_source"] if "real_source" in manifest.columns else manifest["generator"]
        group = real_group.where(manifest["label"] == 0, manifest["generator"])
        frame = pd.DataFrame({"test_set": test_set, "label": manifest["label"], "bin": pd.cut(shrink, EDGES, right=False).astype(str), "group": group})  # fmt: skip
        parts.append(frame.groupby(["test_set", "label", "bin", "group"]).size().rename("n").reset_index())
    return pd.concat(parts, ignore_index=True)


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
    cells = change.join(shift, how="left").reset_index()
    cells.to_csv(out / "cells.csv", index=False)
    bin_sources(args.data).to_csv(out / "bin_sources.csv", index=False)

    # One summary per Base that was scored: the same three small models with that Base.
    bases = [model for model in ("base-lr5e5", "base") if (cells["model"] == model).any()]
    summary = pd.concat([summarize(cells, by_bin, base) for base in bases], ignore_index=True)
    summary.to_csv(out / "summary.csv", index=False)
    for base in bases:
        print(f"\nLadder with {base}")
        for row in summary[summary["base"] == base].itertuples():
            value = f"{row.value:.4f}" if isinstance(row.value, (float, np.floating)) else row.value
            print(f"  {row.quantity}: {value}")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
