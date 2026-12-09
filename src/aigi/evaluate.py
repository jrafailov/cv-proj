"""Score a trained run on one test set under each damage condition.

    uv run python -m aigi.evaluate runs/<run_id> manifest=... split=practice \
        test_set=practice conditions=[clean,jpeg50]

Prints AUROC per condition, and appends to results/scores.parquet (one row per
image and condition) and results/results.parquet (one row per test set and
condition). Re-running replaces that run's earlier rows for the same test set.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torchvision import transforms

from aigi import degrade
from aigi.dataset import ManifestDataset, load_manifest
from aigi.metrics import auroc, bootstrap_auroc
from aigi.models import create_model, normalization, param_count
from aigi.train import pick_device

DEFAULTS = {
    "manifest": None,  # default: the manifest the run trained on
    "split": "practice",  # None scores every row, for test sets without splits
    "test_set": "practice",
    "conditions": ["clean", "jpeg50"],
    "batch_size": 64,
    "num_workers": 0,
    "device": "auto",
    "seed": 0,
    "n_bootstrap": 1000,
    "results_dir": "results",
}


def load_run(run_dir, device):
    run_dir = Path(run_dir)
    run_cfg = OmegaConf.load(run_dir / "config.yaml")
    model = create_model(run_cfg.model, pretrained=False)
    state = torch.load(run_dir / "checkpoint.pt", map_location="cpu")
    model.load_state_dict(state["model"])
    return run_cfg, model.to(device).eval()


def is_taught(run_cfg):
    """Whether the run learned from a teacher, as its config says.

    Runs trained before distillation existed have no `taught` key. None of them had a teacher.
    """
    return bool(run_cfg.get("taught", False))


@torch.no_grad()
def score(model, df, condition, cfg, device):
    mean, std = normalization(model)
    transform = transforms.Compose(
        [
            transforms.Lambda(lambda img: degrade.apply(condition, img, seed=cfg.seed)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    loader = DataLoader(
        ManifestDataset(df, transform), batch_size=cfg.batch_size, num_workers=cfg.num_workers
    )
    ids, scores = [], []
    for x, _, batch_ids in loader:
        scores.append(model(x.to(device)).squeeze(1).float().cpu().numpy())
        ids.extend(batch_ids)
    return ids, np.concatenate(scores)


def append(path, new, key_cols):
    """Append rows, dropping earlier rows that share the same key."""
    if path.exists():
        old = pd.read_parquet(path)
        keys = new[key_cols].drop_duplicates()
        old = old.merge(keys, on=key_cols, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        new = pd.concat([old, new], ignore_index=True)
    new.to_parquet(path, index=False)


def evaluate(run_dir, cfg):
    device = pick_device(cfg.device)
    run_cfg, model = load_run(run_dir, device)
    df = load_manifest(cfg.manifest or run_cfg.manifest, split=cfg.split)
    labels = df["label"].to_numpy()
    n_fake = int(labels.sum())
    n_real = len(labels) - n_fake

    score_rows, result_rows = [], []
    for condition in cfg.conditions:
        ids, s = score(model, df, condition, cfg, device)
        a = auroc(labels, s)
        lo, hi = bootstrap_auroc(labels, s, n_resamples=cfg.n_bootstrap, seed=cfg.seed)
        print(f"{run_cfg.run_id}  {cfg.test_set:<12} {condition:<10} AUROC {a:.3f}  [{lo:.3f}, {hi:.3f}]")
        score_rows.append(
            pd.DataFrame(
                {
                    "run_id": run_cfg.run_id,
                    "test_set": cfg.test_set,
                    "condition": condition,
                    "id": ids,
                    "label": labels,
                    "score": s,
                }
            )
        )
        result_rows.append(
            {
                "run_id": run_cfg.run_id,
                "git_commit": run_cfg.git_commit,
                "model": run_cfg.model,
                "params": param_count(model),
                "gmacs": np.nan,  # filled in by cost.py
                "taught": is_taught(run_cfg),
                "seed": run_cfg.seed,
                "test_set": cfg.test_set,
                "condition": condition,
                "severity": None,
                "n_real": n_real,
                "n_fake": n_fake,
                "auroc": a,
                "auroc_lo": lo,
                "auroc_hi": hi,
                "threshold": np.nan,  # fixed-FPR threshold not implemented yet
                "fpr": np.nan,
                "fnr": np.nan,
            }
        )

    out = Path(cfg.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    key = ["run_id", "test_set", "condition"]
    append(out / "scores.parquet", pd.concat(score_rows, ignore_index=True), key)
    append(out / "results.parquet", pd.DataFrame(result_rows), key)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cfg = OmegaConf.merge(OmegaConf.create(DEFAULTS), OmegaConf.from_dotlist(sys.argv[2:]))
    evaluate(sys.argv[1], cfg)
