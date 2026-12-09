"""Test: do the detectors read JPEG quality 75 compression as a sign of a real photo?

    uv run python scripts/jpeg_history_test.py [--runs ladder-atto ladder-base ...]

The defaults are the first version of the data. For the rebuilt data, name its
runs and manifests:

    uv run python scripts/jpeg_history_test.py --runs v2-atto-s0 v2-base-s0 \
        --commfor-eval data/v2/commfor_eval/manifest_clean.parquet \
        --openfake data/v2/openfake/manifest_clean.parquet --results-dir results_jpeg75_v2

Why ask. In the training set every real that arrived as a JPEG is at quality 75
(11,205 COCO and VISION photos), and 98% of the fakes arrived as PNG. A model
can therefore lower its loss by learning "compressed at quality 75 means real",
which says nothing about whether a generator made the image.

The test. Score each test set twice with the same model: once as it is
("clean"), and once after compressing every image at JPEG quality 75
("jpeg75"). If the shortcut is in use, compressing an image moves its score
toward "real" whatever the image is, so fewer reals and fewer fakes get called
fake. The scores go to --results-dir, apart from the ladder's results, and the
table printed at the end gives the share of each group called fake both ways.
"Called fake" here means a score above 0, not the fixed threshold of
scripts/fill_thresholds.py, so these shares do not match Figure 5.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from aigi import degrade
from aigi.evaluate import DEFAULTS, evaluate

# test set: its manifest in the first version of the data
TEST_SETS = {
    "commfor_eval": "data/commfor_eval/manifest.parquet",
    "openfake": "data/openfake/manifest.parquet",
}


def jpeg75(img, seed=0):
    """JPEG quality 75 with 4:2:0 chroma, which is what Pillow writes by default."""
    return degrade._jpeg(img, quality=75, subsampling=2)


def arrival_format(jpeg_quality):
    """How the original was stored: not a JPEG, or a JPEG below, at or above quality 75."""
    if pd.isna(jpeg_quality):
        return "not JPEG"
    if jpeg_quality == 75:
        return "JPEG q75"
    return "JPEG below q75" if jpeg_quality < 75 else "JPEG above q75"


def group_of(manifest):
    """Reals by where they came from and how they were stored; fakes by how they were stored."""
    source = manifest["real_source"] if "real_source" in manifest else manifest["generator"]
    arrived = manifest["jpeg_quality"].map(arrival_format)
    return ("real, " + source + ", " + arrived).where(manifest["label"] == 0, "fake, " + arrived)


def called_fake_table(scores, manifest):
    """Share of each group called fake (score above 0), one column per run and condition."""
    groups = manifest[["id"]].assign(group=group_of(manifest))
    table = (
        scores.assign(called_fake=scores["score"] > 0)
        .merge(groups, on="id")
        .groupby(["group", "run_id", "condition"])["called_fake"]
        .mean()
        .unstack(["run_id", "condition"])
    )
    counts = groups["group"].value_counts()
    table.index = [f"{group} (n={counts[group]})" for group in table.index]
    return table


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["ladder-atto", "ladder-pico", "ladder-nano", "ladder-base"])
    p.add_argument("--runs-dir", default="runs", help="the folder that holds the runs")
    p.add_argument("--commfor-eval", default=TEST_SETS["commfor_eval"], help="manifest of CommunityForensics-Eval")
    p.add_argument("--openfake", default=TEST_SETS["openfake"], help="manifest of the OpenFake sample")
    p.add_argument("--results-dir", default="results_jpeg75")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--table-only", action="store_true", help="print the table from saved scores")
    args = p.parse_args(argv)
    manifests = {"commfor_eval": args.commfor_eval, "openfake": args.openfake}

    # A condition for this test only. The ladder's four conditions are unchanged.
    degrade.CONDITIONS["jpeg75"] = jpeg75
    for run in [] if args.table_only else args.runs:
        for test_set, manifest in manifests.items():
            overrides = {
                "manifest": manifest,
                "split": "test",
                "test_set": test_set,
                "conditions": ["clean", "jpeg75"],
                "num_workers": args.num_workers,
                "results_dir": args.results_dir,
            }
            evaluate(Path(args.runs_dir) / run, OmegaConf.merge(OmegaConf.create(DEFAULTS), overrides))
            sys.stdout.flush()

    scores = pd.read_parquet(Path(args.results_dir) / "scores.parquet")
    for test_set, manifest_path in manifests.items():
        table = called_fake_table(scores[scores["test_set"] == test_set], pd.read_parquet(manifest_path))
        print(f"\n{test_set}: share called fake")
        print(table.round(2).to_string())


if __name__ == "__main__":
    main()
