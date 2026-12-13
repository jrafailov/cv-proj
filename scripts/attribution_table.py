"""Attribution of the Eval drop between the first version and the rebuild (task V5), on Atto.

    uv run python scripts/attribution_table.py

The rebuild changed two things that move clean scores: the JPEG history (mixed
as downloaded, or one shared quality 75 pass) and the crop (cut at native
resolution, or after a resize to 256). Atto has three seeds in each of the four
combinations, each trained and tested on data built the same way:

    native crop, mixed history     results/                     runs ladder-atto*
    native crop, shared history    experiment_results/results_q75eq/               runs q75eq-atto*
    resize, shared history         experiment_results/results_v2/                  runs v2-atto-s*
    resize, mixed history          experiment_results/results_attribution_resize_mixed_history/

In the native-crop, shared-history cell the quality 75 pass was applied to the
256 crop (scripts/equalize_jpeg_history.py). In the resize cells it is applied
to the full-size image before the resize.

Output: outputs/attribution/cells.csv (clean AUROC per cell, test set and seed)
and the table printed here, mean of three seeds with the two effects computed
each way.
"""

import argparse
from pathlib import Path

import pandas as pd

OUT = Path("outputs/attribution")
# (crop, history): (results folder, run-id prefix, suffix of the test-set names in that folder)
CELLS = {
    ("native", "mixed"): ("results", "ladder-atto", ""),
    ("native", "shared"): ("experiment_results/results_q75eq", "q75eq-atto", "_q75"),
    ("resize", "shared"): ("experiment_results/results_v2", "v2-atto", ""),
    ("resize", "mixed"): ("experiment_results/results_attribution_resize_mixed_history", "resize-mixedhistory-atto", ""),
}
TEST_SETS = ["commfor_eval", "openfake", "practice"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    for (crop, history), (folder, prefix, suffix) in CELLS.items():
        results = pd.read_parquet(Path(folder) / "results.parquet")
        rows = results[results["run_id"].str.startswith(prefix) & (results["condition"] == "clean")]
        rows = rows.assign(test_set=rows["test_set"].str.removesuffix(suffix) if suffix else rows["test_set"])
        rows = rows[rows["test_set"].isin(TEST_SETS)] if not suffix else rows[results.loc[rows.index, "test_set"].str.endswith(suffix)]
        parts.append(rows[["run_id", "seed", "test_set", "auroc"]].assign(crop=crop, history=history))
    cells = pd.concat(parts, ignore_index=True)
    cells.to_csv(out / "cells.csv", index=False)

    mean = cells.groupby(["test_set", "crop", "history"])["auroc"].agg(["mean", "min", "max", "count"])
    print(mean.round(3).to_string())
    for test_set in TEST_SETS:
        if test_set not in mean.index.get_level_values(0):
            continue
        m = mean.loc[test_set]["mean"]
        if len(m) < 4:
            continue
        print(f"\n{test_set}: first version {m['native', 'mixed']:.3f}, rebuild {m['resize', 'shared']:.3f}, "
              f"change {m['resize', 'shared'] - m['native', 'mixed']:+.3f}")
        print(f"  shared history, at native crop {m['native', 'shared'] - m['native', 'mixed']:+.3f}, "
              f"at resize {m['resize', 'shared'] - m['resize', 'mixed']:+.3f}")
        print(f"  resize, at mixed history {m['resize', 'mixed'] - m['native', 'mixed']:+.3f}, "
              f"at shared history {m['resize', 'shared'] - m['native', 'shared']:+.3f}")


if __name__ == "__main__":
    main()
