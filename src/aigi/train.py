"""Train one ladder model on a manifest's train split.

    uv run python -m aigi.train configs/skeleton.yaml [key=value ...]

Writes runs/<run_id>/config.yaml (resolved config, git commit, seed) and
runs/<run_id>/checkpoint.pt, saved every epoch. Re-running the same run_id
resumes from the last saved epoch.

Not yet here, from the plan: training damage augmentation, mid-epoch
checkpoints every 10 minutes for the cluster's idle timeout.
"""

import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torchvision import transforms

from aigi.dataset import ManifestDataset, load_manifest
from aigi.models import create_model, normalization, param_count

DEFAULTS = {
    "run_id": None,  # default: <model>-<timestamp>
    "model": "atto",
    "pretrained": True,
    "manifest": "data/fake/manifest.parquet",
    "max_images": None,  # cap on training images, for quick runs
    "epochs": 1,
    "warmup_epochs": 0,
    "batch_size": 32,
    "lr": 1e-4,
    "weight_decay": 0.05,
    "seed": 0,
    "num_workers": 0,
    "device": "auto",
    "runs_dir": "runs",
}


def git_state():
    def run(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    commit = run("rev-parse", "HEAD") or "unknown"
    dirty = bool(run("status", "--porcelain", "--untracked-files=no"))
    return commit, dirty


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cosine_with_warmup(optimizer, warmup_steps, total_steps):
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def load_config(argv):
    cfg = OmegaConf.create(DEFAULTS)
    args = list(argv)
    if args and args[0].endswith((".yaml", ".yml")):
        cfg = OmegaConf.merge(cfg, OmegaConf.load(args.pop(0)))
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args))
    if cfg.run_id is None:
        cfg.run_id = f"{cfg.model}-{time.strftime('%Y%m%d-%H%M%S')}"
    return cfg


def train(cfg):
    run_dir = Path(cfg.runs_dir) / cfg.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "checkpoint.pt"

    commit, dirty = git_state()
    if dirty:
        print("warning: uncommitted changes, this run doesn't count for results", file=sys.stderr)
    OmegaConf.save(
        OmegaConf.merge(cfg, {"git_commit": commit, "git_dirty": dirty}), run_dir / "config.yaml"
    )

    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    model = create_model(cfg.model, pretrained=cfg.pretrained).to(device)
    mean, std = normalization(model)

    df = load_manifest(cfg.manifest, split="train")
    if cfg.max_images is not None and len(df) > cfg.max_images:
        df = df.sample(n=cfg.max_images, random_state=cfg.seed).reset_index(drop=True)
    transform = transforms.Compose(
        [
            transforms.RandomCrop(224, pad_if_needed=True),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    loader = DataLoader(
        ManifestDataset(df, transform),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=len(df) > cfg.batch_size,
        generator=torch.Generator().manual_seed(cfg.seed),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = cosine_with_warmup(
        optimizer, cfg.warmup_epochs * len(loader), cfg.epochs * len(loader)
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    # bf16 autocast on CUDA only; MPS and CPU train in fp32
    use_bf16 = device.type == "cuda"

    start_epoch = 0
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"] + 1
        print(f"resuming {cfg.run_id} from epoch {start_epoch}")

    print(
        f"{cfg.run_id}: {cfg.model} ({param_count(model) / 1e6:.1f}M params) "
        f"on {device}, {len(df)} images, {cfg.epochs} epochs"
    )
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        total, n, t0 = 0.0, 0, time.time()
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device, torch.float32)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(x).squeeze(1)
            loss = loss_fn(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(y)
            n += len(y)
        print(f"epoch {epoch + 1}/{cfg.epochs}  loss {total / n:.4f}  {time.time() - t0:.0f}s")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
            },
            ckpt_path,
        )
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    train(load_config(sys.argv[1:]))
