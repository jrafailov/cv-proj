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

With --check, every run's AUROC is compared with a committed results table first, and the
script stops if any differs: the scores must be the ones the report's numbers came from.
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


def model_of(run_id: str) -> str:
    """'big500koi-base-s0-lr5e5' -> 'base'."""
    return run_id.split("-")[1]


def curves(scores: pd.DataFrame, check: pd.DataFrame | None = None) -> pd.DataFrame:
    per_run = []
    for (run_id, test_set, condition), rows in scores.groupby(["run_id", "test_set", "condition"]):
        labels, values = rows["label"].to_numpy(), rows["score"].to_numpy()
        auroc = roc_auc_score(labels, values)
        if check is not None:
            want = check.loc[(run_id, test_set, condition), "auroc"]
            if abs(auroc - want) > TOLERANCE:
                raise SystemExit(f"{run_id} {test_set} {condition}: AUROC {auroc:.6f} from the scores, {want:.6f} in the table")
        per_run.append((model_of(run_id), test_set, condition, auroc, run_curve(labels, values)))
    out = []
    table = pd.DataFrame(per_run, columns=["model", "test_set", "condition", "auroc", "tpr"])
    for (model, test_set, condition), group in table.groupby(["model", "test_set", "condition"], sort=False):
        out.append(pd.DataFrame({
            "model": model, "test_set": test_set, "condition": condition, "seeds": len(group),
            "auroc": group["auroc"].mean(), "fpr": GRID, "tpr": np.mean(np.stack(group["tpr"].to_list()), axis=0),
        }))  # fmt: skip
    return pd.concat(out, ignore_index=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scores", required=True, help="a scores.parquet")
    p.add_argument("--check", default="docs/results/ladders/open_images_500k_input.csv",
                   help="results table every run's AUROC must match; pass '' to skip")  # fmt: skip
    p.add_argument("--out", default="docs/results/roc/open_images_500k_input.csv")
    args = p.parse_args(argv)

    check = pd.read_csv(args.check).set_index(["run_id", "test_set", "condition"]) if args.check else None
    result = curves(pd.read_parquet(args.scores), check)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.round(6).to_csv(out, index=False)
    print(f"wrote {out}: {result.groupby(['model', 'test_set', 'condition']).ngroups} curves"
          + (f", every run's AUROC matches {args.check}" if args.check else ""))  # fmt: skip


if __name__ == "__main__":
    main()
