"""Score runs with each damage condition applied to the stored 256 crop (input order).

    uv run python scripts/score_input_order.py                    # every v2- and big500k- run
    uv run python scripts/score_input_order.py runs/v2-atto-s0    # only the runs named

The rebuilt data stores each condition applied to the full-size image before the
resize to 256 (platform order), and scripts/score_v2.py scores those stored
images. This script scores the other order. It reads the rebuilt clean crops and
applies each condition to the 256 crop, the way training does, then takes the
center 224. It needs no originals and no new images.

Why both. In platform order a large original loses most of its damage when it is
shrunk to 256 and a small one keeps it, so the strength of a condition depends
on image size. In input order every image gets the same strength. On a 256 crop
the 1080 pixel cap of `social` never applies, so here `social` is JPEG 80 only.

Output. `scores.parquet` and `results.parquet` in --results-dir, with the same
columns `aigi.evaluate` writes. `aigi.evaluate` replaces rows that share a run,
test set and condition, so this script must not write into the folder that holds
the platform-order results. It marks its own folder with a file named
INPUT_ORDER and stops if asked to write into a results folder without one.

A run that already has all four conditions for a test set is skipped, so the
command can be stopped and started again. At the end it prints each model's
damage drop (clean AUROC minus the condition's AUROC, mean of the seeds) and
saves it as `damage_drops.csv`. With --platform-results it puts the two orders
side by side. That option takes one folder of scripts/score_v2.py results or
several, since the 50K and the 500K runs were scored into two:

    uv run python scripts/score_input_order.py --table-only \
        --platform-results results_v2 results_v2_pilot
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from aigi.evaluate import DEFAULTS, evaluate
from score_v2 import CONDITIONS, TEST_SETS

MARKER = "INPUT_ORDER"
RUN_PREFIXES = ("v2-", "big500k-")
KEY = ["ladder", "model", "test_set", "condition"]


def find_runs(runs_dir):
    """Every finished run under `runs_dir` whose id starts with one of RUN_PREFIXES."""
    runs = sorted(
        path for path in Path(runs_dir).iterdir()
        if path.name.startswith(RUN_PREFIXES) and (path / "checkpoint.pt").exists()
    )  # fmt: skip
    if not runs:
        sys.exit(f"no runs starting with {' or '.join(RUN_PREFIXES)} under {runs_dir}")
    return runs


def claim_results_dir(path):
    """Create the results folder, or stop if it holds results of the other order."""
    path = Path(path)
    marker = path / MARKER
    if (path / "results.parquet").exists() and not marker.exists():
        sys.exit(
            f"{path} already holds results and has no {MARKER} file, so it is not this script's "
            "folder. Writing here would replace the platform-order rows. Pick another --results-dir."
        )
    path.mkdir(parents=True, exist_ok=True)
    marker.write_text("Damage applied to the stored 256 crop. Written by scripts/score_input_order.py.\n")
    return path


def already_scored(results_dir, run_id, test_set):
    """True when this run has a result row for every condition on this test set."""
    path = results_dir / "results.parquet"
    if not path.exists():
        return False
    rows = pd.read_parquet(path, columns=["run_id", "test_set", "condition"])
    done = rows[(rows["run_id"] == run_id) & (rows["test_set"] == test_set)]["condition"]
    return set(CONDITIONS) <= set(done)


def damage_drops(results):
    """Clean AUROC minus each damaged condition's AUROC, per ladder, model and test set.

    The drop is taken within each run, then averaged over that model's seeds. The
    ladder is the first part of the run id, so `v2-atto-s0` belongs to ladder `v2`.
    """
    results = results.assign(ladder=results["run_id"].str.split("-").str[0])
    clean = results[results["condition"] == "clean"].set_index(["run_id", "test_set"])["auroc"]
    damaged = results[results["condition"] != "clean"]
    drop = damaged.join(clean.rename("clean"), on=["run_id", "test_set"])
    drop = drop.assign(drop=drop["clean"] - drop["auroc"])
    return drop.groupby(KEY)["drop"].agg(["mean", "min", "max", "count"]).rename(columns={"count": "seeds"})


def read_platform_results(folders):
    """The platform-order rows of one or several results folders, as one table."""
    results = pd.concat([pd.read_parquet(Path(folder) / "results.parquet") for folder in folders], ignore_index=True)
    # A run in two folders would count twice in its model's mean over the seeds.
    repeated = results[results.duplicated(["run_id", "test_set", "condition"])]["run_id"].unique()
    if len(repeated):
        sys.exit(f"these runs are in more than one --platform-results folder: {sorted(repeated)}")
    return results


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", help="run folders; default is every v2- and big500k- run")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--data", default="data/v2")
    p.add_argument("--results-dir", default="results_v2_input")
    p.add_argument("--platform-results", nargs="+",
                   help="one or several folders of scripts/score_v2.py results, to compare the two orders")  # fmt: skip
    p.add_argument("--test-sets", nargs="+", default=list(TEST_SETS), choices=TEST_SETS)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--table-only", action="store_true", help="print the table from saved results")
    args = p.parse_args(argv)

    out = claim_results_dir(args.results_dir)
    runs = [] if args.table_only else ([Path(run) for run in args.runs] or find_runs(args.runs_dir))
    for run in runs:
        run_id = OmegaConf.load(run / "config.yaml").run_id
        for test_set in args.test_sets:
            folder, split = TEST_SETS[test_set]
            manifest = Path(args.data) / folder / "manifest_clean.parquet"
            if not manifest.exists():
                print(f"{run_id} {test_set}: {manifest} is not built, skipped", flush=True)
                continue
            if already_scored(out, run_id, test_set):
                print(f"{run_id} {test_set}: already scored, skipped", flush=True)
                continue
            overrides = {
                "manifest": str(manifest),
                "split": split,
                "test_set": test_set,
                "conditions": CONDITIONS,
                "batch_size": args.batch_size,
                "num_workers": args.num_workers,
                "results_dir": str(out),
            }
            evaluate(run, OmegaConf.merge(OmegaConf.create(DEFAULTS), overrides))
            sys.stdout.flush()

    if not (out / "results.parquet").exists():
        sys.exit("nothing was scored")
    table = damage_drops(pd.read_parquet(out / "results.parquet"))
    title = "Damage drop in input order: clean AUROC minus the condition's, mean of the seeds"
    if args.platform_results:
        platform = damage_drops(read_platform_results(args.platform_results))
        table = table.add_suffix("_input").join(platform.add_suffix("_platform"), how="outer")
        title = "Damage drop in both orders: clean AUROC minus the condition's, mean of the seeds"
    table.to_csv(out / "damage_drops.csv")
    print(f"\n{title}")
    print(table.round(3).to_string())
    print(f"\nwritten to {out / 'damage_drops.csv'}")


if __name__ == "__main__":
    main()
