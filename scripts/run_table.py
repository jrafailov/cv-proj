"""One row per training run: final loss, practice AUROC, training time, commit, resumed.

Reads each run's config.yaml, the training logs kept on the machine that trained it,
and the clean rows of results.parquet. Writes run_table.csv and run_table_rows.md.

    uv run python scripts/run_table.py --out outputs/run-table

The logs are the stdout of `aigi.train` ("epoch k/N  loss X  Ts"). A run that was
trained elsewhere and has no log here is listed in ELSEWHERE with where its numbers
were read from.
"""
import argparse
import re
from pathlib import Path

import pandas as pd
import yaml

# ladder name, run id prefix, results folder, training logs (later files win)
LADDERS = [
    ("50K", "v2-", "experiment_results/results_v2", ["data/overnight/v2/train.log"]),
    ("500K", "big500k-", "experiment_results/results_v2_pilot",
     ["data/overnight/pilot_500k.log", "data/overnight/v2/train-500k.log"]),
]
# Runs trained on the cluster (one A100). The numbers were read off the cluster
# terminal on Dec 5; the checkpoints and configs were then copied to this machine.
ELSEWHERE = {
    "v2-base-s1": {"final_loss": 0.0030, "train_seconds": 2160, "machine": "cluster A100"},
    "v2-base-s2": {"final_loss": 0.0034, "train_seconds": 2160, "machine": "cluster A100"},
}
HEADER = re.compile(r"^(\S+): \w+ \([\d.]+M params\) on \w+, (\d+) images, (\d+) epochs")
EPOCH = re.compile(r"^epoch (\d+)/(\d+)\s+loss ([\d.]+)\s+(\d+)s")
RESUME = re.compile(r"^resuming (\S+) at epoch (\d+), step (\d+)")
ORDER = {"atto": 0, "pico": 1, "nano": 2, "base": 3}


def read_logs(paths):
    """run id -> {"losses": [...], "seconds": int, "resumes": [(epoch, step)], "epochs": N}."""
    runs = {}
    for path in paths:
        current = None
        for line in Path(path).read_text().splitlines():
            if m := RESUME.match(line):
                runs.setdefault(m[1], new_run())["resumes"].append((int(m[2]), int(m[3])))
            elif m := HEADER.match(line):
                current = runs.setdefault(m[1], new_run())
                current["epochs"] = int(m[3])
            elif (m := EPOCH.match(line)) and current is not None:
                current["losses"].append(float(m[3]))
                current["seconds"] += int(m[4])
    return runs


def new_run():
    return {"losses": [], "seconds": 0, "resumes": [], "epochs": None}


def resumed_text(log, steps_per_epoch):
    """Say whether a run resumed. A resume at step 0 past the last epoch redid nothing."""
    real = [(e, s) for e, s in log["resumes"] if not (s == 0 and e > log["epochs"])]
    if not real:
        if log["resumes"]:
            return "no (restarted after it had finished; nothing was retrained)"
        return "no"
    e, s = real[-1]
    return f"yes, at step {s:,} of {steps_per_epoch:,} in epoch {e}"


def build(repo):
    rows = []
    for ladder, prefix, results_dir, logs in LADDERS:
        log = read_logs([repo / p for p in logs])
        res = pd.read_parquet(repo / results_dir / "results.parquet")
        clean = res[res.condition == "clean"].pivot(index="run_id", columns="test_set", values="auroc")
        for run_dir in sorted((repo / "runs").glob(prefix + "*")):
            cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
            run_id = cfg["run_id"]
            row = {
                "ladder": ladder, "run_id": run_id, "model": cfg["model"], "seed": cfg["seed"],
                "lr": cfg["lr"], "epochs": cfg["epochs"],
                "commit": cfg["git_commit"][:7], "tree_clean": not cfg["git_dirty"],
            }
            if run_id in ELSEWHERE:
                row |= ELSEWHERE[run_id] | {"resumed": "no"}
            else:
                one = log[run_id]
                steps = -(-int(len(pd.read_parquet(repo / cfg["manifest"], columns=["split"])
                                   .query("split == 'train'"))) // cfg["batch_size"])
                row |= {"final_loss": one["losses"][-1], "train_seconds": one["seconds"],
                        "machine": "desktop RTX 4070 Ti", "resumed": resumed_text(one, steps)}
            for test_set in ("practice", "commfor_eval", "openfake"):
                row[f"auroc_{test_set}"] = round(float(clean.loc[run_id, test_set]), 4)
            row["in_drive_means"] = "yes"
            rows.append(row)
    table = pd.DataFrame(rows)
    table["_l"] = table.ladder.map({name: i for i, (name, *_) in enumerate(LADDERS)})
    table["_m"] = table.model.map(ORDER)
    return table.sort_values(["_l", "_m", "seed"]).drop(columns=["_l", "_m"]).reset_index(drop=True)


def minutes(seconds):
    return f"{seconds / 60:.0f} min"


def to_markdown(table):
    lines = ["| ladder | run | final loss | practice | Eval | OpenFake | training time | machine | commit | resumed |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in table.itertuples():
        lines.append(f"| {r.ladder} | `{r.run_id}` | {r.final_loss:.4f} | {r.auroc_practice:.3f} | "
                     f"{r.auroc_commfor_eval:.3f} | {r.auroc_openfake:.3f} | {minutes(r.train_seconds)} | "
                     f"{r.machine} | `{r.commit}` | {r.resumed} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="One row per training run, from configs, logs and results.")
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("outputs/run-table"))
    args = ap.parse_args()
    table = build(args.repo)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "run_table.csv", index=False)
    (args.out / "run_table_rows.md").write_text(to_markdown(table) + "\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
