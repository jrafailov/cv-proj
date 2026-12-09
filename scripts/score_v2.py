"""Score a run on the rebuilt (v2) test sets, where each damage condition is stored as images.

    uv run python scripts/score_v2.py runs/<run_id> [--results-dir results_v2]

scripts/rebuild_from_originals.py applies each condition to the full-size
original and stores the result, with one manifest per condition. So this script
reads each condition's manifest and scores its images with no further damage.
It uses `aigi.evaluate.score`, the same function that scores the first version,
and writes the same two tables with the same columns, into --results-dir.

Test sets: the practice split of the training data, CommunityForensics-Eval and
the OpenFake sample. A test set whose manifests are not built yet is skipped
with a message.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from aigi.dataset import load_manifest
from aigi.evaluate import append, is_taught, load_run, score
from aigi.metrics import auroc, bootstrap_auroc
from aigi.models import param_count
from aigi.train import pick_device

CONDITIONS = ["clean", "jpeg50", "downscale", "social"]
# test set: (folder under data/v2, split)
TEST_SETS = {
    "practice": ("commfor_small", "practice"),
    "commfor_eval": ("commfor_eval", "test"),
    "openfake": ("openfake", "test"),
}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--data", default="data/v2")
    p.add_argument("--results-dir", default="results_v2")
    p.add_argument("--test-sets", nargs="+", default=list(TEST_SETS), choices=TEST_SETS)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    device = pick_device("auto")
    run_cfg, model = load_run(args.run_dir, device)
    cfg = OmegaConf.create({"seed": args.seed, "batch_size": args.batch_size, "num_workers": args.num_workers})

    score_rows, result_rows = [], []
    for test_set in args.test_sets:
        folder, split = TEST_SETS[test_set]
        for condition in CONDITIONS:
            manifest = Path(args.data) / folder / f"manifest_{condition}.parquet"
            if not manifest.exists():
                print(f"{test_set} {condition}: {manifest} is not built, skipped")
                continue
            df = load_manifest(manifest, split=split)
            labels = df["label"].to_numpy()
            # "clean" here means no damage is added: the stored images already carry the condition's.
            ids, scores = score(model, df, "clean", cfg, device)
            value = auroc(labels, scores)
            low, high = bootstrap_auroc(labels, scores, seed=args.seed)
            print(f"{run_cfg.run_id}  {test_set:<12} {condition:<10} AUROC {value:.3f}  [{low:.3f}, {high:.3f}]", flush=True)
            score_rows.append(
                pd.DataFrame(
                    {"run_id": run_cfg.run_id, "test_set": test_set, "condition": condition,
                     "id": ids, "label": labels, "score": scores}
                )  # fmt: skip
            )
            result_rows.append(
                {
                    "run_id": run_cfg.run_id,
                    "git_commit": run_cfg.git_commit,
                    "model": run_cfg.model,
                    "params": param_count(model),
                    "gmacs": np.nan,
                    "taught": is_taught(run_cfg),
                    "seed": run_cfg.seed,
                    "test_set": test_set,
                    "condition": condition,
                    "severity": None,
                    "n_real": int((labels == 0).sum()),
                    "n_fake": int(labels.sum()),
                    "auroc": value,
                    "auroc_lo": low,
                    "auroc_hi": high,
                    "threshold": np.nan,  # scripts/fill_thresholds.py fills these three
                    "fpr": np.nan,
                    "fnr": np.nan,
                }
            )
    if not result_rows:
        return
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    key = ["run_id", "test_set", "condition"]
    append(out / "scores.parquet", pd.concat(score_rows, ignore_index=True), key)
    append(out / "results.parquet", pd.DataFrame(result_rows), key)


if __name__ == "__main__":
    main()
