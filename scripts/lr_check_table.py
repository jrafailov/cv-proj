"""Learning-rate check (the plan's extension 5): the small models at 5e-5 against 1e-4.

    uv run python scripts/lr_check_table.py

Atto, Pico and Nano were trained on the 500K set at learning rate 1e-4 (run ids
`big500k-<model>-s<seed>`) and again at 5e-5 with nothing else changed
(`500k-<model>-lr5e5-s<seed>`). Base is included for scale: its 1e-4 and 5e-5
runs are the ones already scored (`big500k-base-s<seed>`,
`fix-big500k-base-s<seed>-lr5e5`).

For every model, test set and condition this prints the mean AUROC over the
seeds at each rate, the difference, and in how many seeds the 5e-5 run is the
higher one. Platform order is damage on the full-size image, input order is
damage on the stored 256 crop. Clean rows are the same in both.

Output: outputs/learning-rate-check/lr_check.csv (every cell),
lr_check_clean.md (the clean rows as a table) and lr_check_per_seed_clean.csv
(one row per small-model run: its clean AUROC on each test set and its final
training loss, read from the training logs with `read_logs` of
scripts/run_table.py). A run whose log is not on the machine gets an empty loss.
"""

import argparse
from pathlib import Path

import pandas as pd

from run_table import read_logs

OUT = Path("outputs/learning-rate-check")
# The stdout of `aigi.train` for the small models at each rate.
LOGS = ["data/overnight/pilot_500k.log", "data/overnight/v2/train-500k.log", "data/overnight/dec7lr/*.log"]
MODELS = ["atto", "pico", "nano", "base"]
# order: (rate: [(results folder, run-id prefix)])
SOURCES = {
    "platform": {
        "1e-4": [("experiment_results/results_v2_pilot", "big500k-")],
        "5e-5": [("experiment_results/results_500k_small_models_lr5e5", "500k-"), ("experiment_results/results_v2_basefix", "fix-big500k-base-")],
    },
    "input": {
        "1e-4": [("experiment_results/results_v2_input", "big500k-")],
        "5e-5": [("experiment_results/results_500k_small_models_lr5e5_input_order", "500k-"), ("experiment_results/results_v2_basefix_input", "fix-big500k-base-")],
    },
}


def rows(order, rate):
    parts = []
    for folder, prefix in SOURCES[order][rate]:
        path = Path(folder) / "results.parquet"
        if path.exists():
            results = pd.read_parquet(path)
            parts.append(results[results["run_id"].str.startswith(prefix)])
    return pd.concat(parts, ignore_index=True).assign(order=order, rate=rate)


def per_seed(table, logs):
    """One row per small-model run: clean AUROC on each test set, and the last epoch's training loss."""
    clean = table[(table["order"] == "platform") & (table["condition"] == "clean") & (table["model"] != "base")]
    wide = clean.pivot(index=["model", "seed", "rate", "run_id"], columns="test_set", values="auroc").round(4).reset_index()
    wide["final_training_loss"] = [round(logs[run]["losses"][-1], 4) if run in logs and logs[run]["losses"] else None for run in wide["run_id"]]
    wide = wide.sort_values(["model", "seed", "rate"])
    return wide[["model", "seed", "rate", "commfor_eval", "openfake", "practice", "run_id", "final_training_loss"]]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--logs", nargs="*", default=LOGS, help="training logs, as paths or patterns")
    args = p.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    table = pd.concat([rows(order, rate) for order in SOURCES for rate in SOURCES[order]], ignore_index=True)
    log_files = sorted(path for pattern in args.logs for path in Path().glob(pattern))
    per_seed(table, read_logs(log_files)).to_csv(out / "lr_check_per_seed_clean.csv", index=False)
    key = ["order", "model", "test_set", "condition"]
    wide = table.pivot_table(index=[*key, "seed"], columns="rate", values="auroc").dropna().reset_index()
    wide["higher_at_5e-5"] = wide["5e-5"] > wide["1e-4"]
    summary = wide.groupby(key).agg(
        seeds=("seed", "size"), auroc_1e4=("1e-4", "mean"), auroc_5e5=("5e-5", "mean"), seeds_higher_at_5e5=("higher_at_5e-5", "sum")
    )
    summary["difference"] = summary["auroc_5e5"] - summary["auroc_1e4"]
    summary = summary.reset_index()
    summary["model"] = pd.Categorical(summary["model"], MODELS, ordered=True)
    summary = summary.sort_values(key).round(4)
    summary.to_csv(out / "lr_check.csv", index=False)

    clean = summary[(summary["order"] == "platform") & (summary["condition"] == "clean")]
    lines = ["| test set | model | seeds | 1e-4 | 5e-5 | difference | seeds higher at 5e-5 |", "|---|---|---|---|---|---|---|"]
    for row in clean.sort_values(["test_set", "model"]).itertuples():
        lines.append(
            f"| {row.test_set} | {row.model} | {row.seeds} | {row.auroc_1e4:.3f} | {row.auroc_5e5:.3f} | "
            f"{row.difference:+.3f} | {row.seeds_higher_at_5e5} of {row.seeds} |"
        )
    (out / "lr_check_clean.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
