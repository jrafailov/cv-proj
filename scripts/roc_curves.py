"""Write each model's ROC curve as a small CSV, for scripts/figures/figure_roc.R to draw.

    uv run python scripts/roc_curves.py \
        --scores experiment_results/results_openimages_500k_input_order/scores.parquet

The repo does not track scores.parquet (one row per run, test set, condition and image), so
this boils it down to what the figure needs and the result is committed. --scores is the
headline ladder in input order; the team Drive folder cv-proj-results-dec18 holds a copy.

For every model, test set and condition the output has one curve: the mean of the seeds'
ROC curves, each read at the same GRID false positive rates. Averaging is over seeds only;
nothing is smoothed. The `auroc` column is the mean of the seeds' AUROCs, the number the
report's tables give.

With --check, only the runs a committed results table lists are used, every run's AUROC is
compared with the table first, and the script stops if any differs or is missing: the scores
must be the ones the report's numbers came from.

With --runs-out, every run's own curve is written too, for scripts/figures/figure_roc_runs.R.
The ladder without Open Images comes from two score files, so --scores takes several:

    uv run python scripts/roc_curves.py --scores <three sizes> <replacement Base runs> \
        --check docs/results/ladders/plain_500k_input.csv --out '' \
        --runs-out docs/results/roc/plain_500k_input_runs.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

GRID = np.linspace(0.0, 1.0, 201)  # false positive rates each seed's curve is read at
TOLERANCE = 1e-9


def run_curve(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """True positive rate at each GRID false positive rate, on the run's own ROC curve."""
    fpr, tpr, _ = roc_curve(labels, scores)
    return np.interp(GRID, fpr, tpr)


MODELS = ("atto", "pico", "nano", "base")


def model_of(run_id: str) -> str:
    """'big500koi-base-s0-lr5e5' -> 'base', and so is 'fix-big500k-base-s0-lr5e5'."""
    found = [part for part in run_id.split("-") if part in MODELS]
    if len(found) != 1:
        raise ValueError(f"cannot read one model out of the run id {run_id!r}")
    return found[0]


def run_curves(scores: pd.DataFrame, check: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per run, test set and condition: its AUROC and its curve read at GRID.

    With `check`, only the runs the table lists are kept, every one of them must be in the
    scores, and each AUROC must match the table's.
    """
    if check is not None:
        wanted = set(check.index.get_level_values("run_id"))
        missing = wanted - set(scores["run_id"].unique())
        if missing:
            raise SystemExit(f"the scores have no rows for {sorted(missing)}")
        scores = scores[scores["run_id"].isin(wanted)]
    per_run = []
    for (run_id, test_set, condition), rows in scores.groupby(["run_id", "test_set", "condition"]):
        labels, values = rows["label"].to_numpy(), rows["score"].to_numpy()
        auroc = roc_auc_score(labels, values)
        if check is not None:
            want = check.loc[(run_id, test_set, condition), "auroc"]
            if abs(auroc - want) > TOLERANCE:
                raise SystemExit(f"{run_id} {test_set} {condition}: AUROC {auroc:.6f} from the scores, {want:.6f} in the table")
        per_run.append((run_id, model_of(run_id), test_set, condition, auroc, run_curve(labels, values)))
    return pd.DataFrame(per_run, columns=["run_id", "model", "test_set", "condition", "auroc", "tpr"])


def every_run(table: pd.DataFrame) -> pd.DataFrame:
    """run_curves' table with one row per GRID point, so every run's own curve can be drawn."""
    out = [
        pd.DataFrame({"run_id": r.run_id, "model": r.model, "test_set": r.test_set, "condition": r.condition,
                      "auroc": r.auroc, "fpr": GRID, "tpr": r.tpr})
        for r in table.itertuples()
    ]  # fmt: skip
    return pd.concat(out, ignore_index=True)


def seed_means(table: pd.DataFrame) -> pd.DataFrame:
    """One curve per model, test set and condition: the mean of its seeds' curves."""
    out = []
    for (model, test_set, condition), group in table.groupby(["model", "test_set", "condition"], sort=False):
        out.append(pd.DataFrame({
            "model": model, "test_set": test_set, "condition": condition, "seeds": len(group),
            "auroc": group["auroc"].mean(), "fpr": GRID, "tpr": np.mean(np.stack(group["tpr"].to_list()), axis=0),
        }))  # fmt: skip
    return pd.concat(out, ignore_index=True)


def curves(scores: pd.DataFrame, check: pd.DataFrame | None = None) -> pd.DataFrame:
    return seed_means(run_curves(scores, check))


def write(table: pd.DataFrame, path: str, what: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(out, index=False)
    print(f"wrote {out}: {what}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scores", required=True, nargs="+", help="one or more scores.parquet; their rows are pooled")
    p.add_argument("--check", default="docs/results/ladders/open_images_500k_input.csv",
                   help="results table: only its runs are used and every AUROC must match; pass '' to skip")  # fmt: skip
    p.add_argument("--out", default="docs/results/roc/open_images_500k_input.csv",
                   help="one curve per model, the mean of its seeds; pass '' to skip")  # fmt: skip
    p.add_argument("--runs-out", default="", help="also write every run's own curve here")
    args = p.parse_args(argv)

    check = pd.read_csv(args.check).set_index(["run_id", "test_set", "condition"]) if args.check else None
    columns = ["run_id", "test_set", "condition", "label", "score"]
    scores = pd.concat([pd.read_parquet(path, columns=columns) for path in args.scores], ignore_index=True)
    table = run_curves(scores, check)
    matched = f", every run's AUROC matches {args.check}" if args.check else ""
    if args.out:
        write(seed_means(table), args.out, f"{table.groupby(['model', 'test_set', 'condition']).ngroups} curves{matched}")
    if args.runs_out:
        write(every_run(table), args.runs_out, f"{len(table)} curves, one per run{matched}")


if __name__ == "__main__":
    main()
