"""V6: exact-duplicate overlap between training and test sets, and its effect on AUROC.

    uv run python scripts/overlap_check.py --drive data/drive-dec5

Matches `sha256` of the original files across the training manifests (50K, and the
Open Images pilot) and the two test manifests, and within each manifest. The 500K
manifest has no `sha256`, so it cannot be checked until it carries the original-file
columns (plan F5).

Then every run in `results/{50k,500k,input_order}` is rescored on each test set and condition with
exact duplicates removed: any test image whose original also appears in a training
manifest, and every copy after the first of an original that appears more than once in
the same test set. The table gives AUROC before and after and the change.
"""

import argparse
from pathlib import Path

import pandas as pd

from aigi.metrics import auroc

TRAINING = {
    "train50k": "manifests/data/v2/commfor_small/manifest_clean.parquet",
    "pilot_oi": "manifests/data/pilot_oi/manifest.parquet",
}
TESTS = {
    "commfor_eval": "manifests/data/v2/commfor_eval/manifest_clean.parquet",
    "openfake": "manifests/data/v2/openfake/manifest_clean.parquet",
}
# input_order holds the same runs scored with damage applied to the 256 crop (V1).
LADDERS = ["50k", "500k", "input_order"]


def group_of(manifest):
    """Real source for reals (Eval's `real_source`, else `generator`), generator for fakes."""
    if "real_source" in manifest:
        return manifest["real_source"].where(manifest["label"] == 0, manifest["generator"])
    return manifest["generator"]


def within_duplicates(manifest):
    """Rows whose original already appeared earlier in the same manifest."""
    return manifest["sha256"].duplicated(keep="first")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--drive", default="data/drive-dec5", help="unzipped cv-proj-results-dec5 folder")
    p.add_argument("--out", default="results_v6")
    args = p.parse_args()
    drive, out = Path(args.drive), Path(args.out)
    out.mkdir(exist_ok=True)

    training = {name: pd.read_parquet(drive / path) for name, path in TRAINING.items()}
    tests = {name: pd.read_parquet(drive / path) for name, path in TESTS.items()}

    print("1. Exact duplicates (sha256 of the original file)")
    counts, drop = [], {}
    for test_name, test in tests.items():
        group = group_of(test)
        dropped = pd.Series(False, index=test.index)
        for train_name, train in training.items():
            hit = test["sha256"].isin(set(train["sha256"]))
            dropped |= hit
            for (label, g), n in hit.groupby([test["label"], group]).sum().items():
                if n:
                    counts.append(
                        {"kind": f"in {train_name}", "test_set": test_name, "label": label, "group": g, "n": int(n)}
                    )
            print(f"   {train_name} x {test_name}: {int(hit.sum())} test images")
        within = within_duplicates(test)
        dropped |= within
        for (label, g), n in within.groupby([test["label"], group]).sum().items():
            if n:
                counts.append(
                    {"kind": "repeat within test set", "test_set": test_name, "label": label, "group": g, "n": int(n)}
                )
        mixed = test[test["sha256"].duplicated(keep=False)].groupby("sha256")["label"].nunique().gt(1).sum()
        print(f"   within {test_name}: {int(within.sum())} repeat copies, {int(mixed)} originals with both labels")
        drop[test_name] = set(test.loc[dropped, "id"])
    other = tests["commfor_eval"]["sha256"].isin(set(tests["openfake"]["sha256"])).sum()
    print(f"   commfor_eval x openfake: {int(other)} shared originals")
    for name, train in training.items():
        print(f"   within {name}: {int(within_duplicates(train).sum())} repeat copies")
    counts = pd.DataFrame(counts)
    counts.to_csv(out / "duplicates.csv", index=False)
    if len(counts):
        print("\n   Images dropped from scoring, per test set, label and source or generator")
        print(counts.sort_values("n", ascending=False).to_string(index=False))

    print("\n2. AUROC with exact duplicates removed")
    rows = []
    for ladder in LADDERS:
        scores = pd.read_parquet(drive / f"results/{ladder}/scores.parquet")
        scores = scores[scores["test_set"].isin(TESTS)]
        for (run_id, test_set, condition), g in scores.groupby(["run_id", "test_set", "condition"]):
            keep = ~g["id"].isin(drop[test_set])
            before = auroc(g["label"].to_numpy(), g["score"].to_numpy())
            after = auroc(g.loc[keep, "label"].to_numpy(), g.loc[keep, "score"].to_numpy())
            rows.append(
                {
                    "ladder": ladder,
                    "run_id": run_id,
                    "test_set": test_set,
                    "condition": condition,
                    "n_before": len(g),
                    "n_after": int(keep.sum()),
                    "auroc_before": before,
                    "auroc_after": after,
                    "change": after - before,
                }
            )
    table = pd.DataFrame(rows)
    table["dropped"] = table["n_before"] - table["n_after"]
    table.to_csv(out / "auroc_deduplicated.csv", index=False)
    summary = table.groupby(["ladder", "test_set", "condition"]).agg(
        runs=("run_id", "size"),
        dropped=("dropped", "max"),
        mean_change=("change", "mean"),
        largest_change=("change", lambda c: c.loc[c.abs().idxmax()]),
    )
    print(summary.to_string(float_format=lambda v: f"{v:+.4f}"))
    print(f"\n   Largest change in any of {len(table)} cells: {table['change'].abs().max():.4f}")


if __name__ == "__main__":
    main()
