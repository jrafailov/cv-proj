"""Train one ladder model on a manifest's train split.

    uv run python -m aigi.train configs/skeleton.yaml [key=value ...]

Writes runs/<run_id>/config.yaml (resolved config, git commit, seed) and
runs/<run_id>/checkpoint.pt. The checkpoint is saved at the end of every epoch
and every checkpoint_minutes in between, because the cluster kills idle nodes.
Re-running the same run_id resumes from the last saved step.

With `teacher_logits` set to a file from scripts/teacher_logits.py the run is a
distillation run: it trains on the five fixed crops of each image with
`aigi.distill.distill_loss`. `alpha=0` is the control, the same crops with no
teacher in the loss. The config records `taught`, true when a teacher was used.
"""

import math
import os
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

from aigi.augment import RandomDamage
from aigi.dataset import ManifestDataset, load_manifest
from aigi.distill import FiveCropDataset, distill_loss, load_teacher_logits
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
    "damage_prob": 0.5,  # chance a training image gets blur, downscale or JPEG
    "teacher_logits": None,  # a teacher's saved logits; set, the run trains on the five fixed crops
    "alpha": 0.5,  # weight of the teacher's part of the distillation loss; 0 is the control
    "temperature": 2.0,  # the T of the distillation loss
    "checkpoint_minutes": 10,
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


def epoch_batches(n, batch_size, seed, epoch, drop_last):
    """Batch order for one epoch.

    It depends only on the seed and the epoch, so a resumed run can rebuild the
    same order and skip the batches it already trained on.
    """
    shuffle = torch.Generator().manual_seed(seed * 1000 + epoch)
    order = torch.randperm(n, generator=shuffle).tolist()
    batches = [order[i : i + batch_size] for i in range(0, n, batch_size)]
    if drop_last and len(batches[-1]) < batch_size:
        batches.pop()
    return batches


def save_checkpoint(path, state):
    # write then rename, so a job killed mid-save leaves the old checkpoint intact
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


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
    distill = cfg.teacher_logits is not None
    taught = distill and cfg.alpha > 0
    OmegaConf.save(
        OmegaConf.merge(cfg, {"git_commit": commit, "git_dirty": dirty, "taught": taught}),
        run_dir / "config.yaml",
    )

    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    model = create_model(cfg.model, pretrained=cfg.pretrained).to(device)
    mean, std = normalization(model)

    df = load_manifest(cfg.manifest, split="train")
    if cfg.max_images is not None and len(df) > cfg.max_images:
        df = df.sample(n=cfg.max_images, random_state=cfg.seed).reset_index(drop=True)
    if distill:
        # one of five fixed crops per image, damaged before the crop, with the teacher's logit for it
        to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        logits_table = load_teacher_logits(cfg.teacher_logits, df["id"])
        dataset = FiveCropDataset(df, logits_table, RandomDamage(cfg.damage_prob), to_tensor)
    else:
        transform = transforms.Compose(
            [
                # damage the stored 256 crop before cropping, the order evaluation uses
                RandomDamage(cfg.damage_prob),
                transforms.RandomCrop(224, pad_if_needed=True),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        dataset = ManifestDataset(df, transform)
    drop_last = len(df) > cfg.batch_size
    steps_per_epoch = len(epoch_batches(len(df), cfg.batch_size, cfg.seed, 0, drop_last))

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = cosine_with_warmup(
        optimizer, cfg.warmup_epochs * steps_per_epoch, cfg.epochs * steps_per_epoch
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    # bf16 autocast on CUDA only; MPS and CPU train in fp32
    use_bf16 = device.type == "cuda"

    # epoch and step name the next batch to train on, loss_sum and seen cover the epoch so far
    start_epoch, start_step, loss_sum, seen = 0, 0, 0.0, 0
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, start_step = state["epoch"], state["step"]
        loss_sum, seen = state["loss_sum"], state["seen"]
        print(f"resuming {cfg.run_id} at epoch {start_epoch + 1}, step {start_step}")

    def checkpoint(epoch, step):
        save_checkpoint(
            ckpt_path,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "step": step,
                "loss_sum": loss_sum,
                "seen": seen,
            },
        )

    print(
        f"{cfg.run_id}: {cfg.model} ({param_count(model) / 1e6:.1f}M params) "
        f"on {device}, {len(df)} images, {cfg.epochs} epochs"
    )
    last_save = time.time()
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        batches = epoch_batches(len(df), cfg.batch_size, cfg.seed, epoch, drop_last)
        first_step = start_step if epoch == start_epoch else 0
        loader = DataLoader(dataset, batch_sampler=batches[first_step:], num_workers=cfg.num_workers)
        t0 = time.time()
        for step, batch in enumerate(loader, start=first_step):
            x, y = batch[0].to(device), batch[1].to(device, torch.float32)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(x).squeeze(1)
            if distill:
                teacher = batch[3].to(device, torch.float32)
                loss = distill_loss(logits.float(), teacher, y, cfg.alpha, cfg.temperature)
            else:
                loss = loss_fn(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(y)
            seen += len(y)
            if time.time() - last_save > cfg.checkpoint_minutes * 60:
                checkpoint(epoch, step + 1)
                last_save = time.time()
        print(f"epoch {epoch + 1}/{cfg.epochs}  loss {loss_sum / seen:.4f}  {time.time() - t0:.0f}s")
        loss_sum, seen = 0.0, 0
        checkpoint(epoch + 1, 0)
        last_save = time.time()
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    train(load_config(sys.argv[1:]))
