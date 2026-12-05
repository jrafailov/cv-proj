"""Save the teacher's logit on five fixed crops of every image in the training manifest.

    uv run python scripts/teacher_logits.py [runs/ladder-base]

Distillation step 1 and 2 of the roadmap. The teacher is a finished run. Each
stored image is 256 pixels on a side, and its five 224 crops are the four
corners and the center. No damage is applied: the teacher sees clean crops.

Writes one row per image to `teacher_logits_<run id>.parquet` beside the
manifest the teacher trained on, with the columns `id`, `top_left`,
`top_right`, `bottom_left`, `bottom_right` and `center`. Rows of the practice
split are included too. Student training uses only the train rows; the
practice rows are a check, because their `center` logit must equal the score
`aigi.evaluate` gave the same image with no damage.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from aigi.dataset import ManifestDataset, load_manifest
from aigi.evaluate import load_run
from aigi.models import normalization
from aigi.train import pick_device

CROPS = ["top_left", "top_right", "bottom_left", "bottom_right", "center"]  # FiveCrop's order


def five_crop_transform(model):
    """PIL image in, tensor of shape (5, 3, 224, 224) out, normalized as the model expects."""
    mean, std = normalization(model)
    to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose(
        [
            transforms.FiveCrop(224),
            transforms.Lambda(lambda crops: torch.stack([to_tensor(crop) for crop in crops])),
        ]
    )


@torch.no_grad()
def five_crop_logits(model, df, device, batch_size, num_workers):
    """One row per image: its id and the model's logit on each of the five crops."""
    dataset = ManifestDataset(df, five_crop_transform(model))
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    ids, logits = [], []
    for done, (x, _, batch_ids) in enumerate(loader, start=1):
        n_images = x.shape[0]
        out = model(x.flatten(0, 1).to(device))  # the five crops of an image become five inputs
        logits.append(out.view(n_images, len(CROPS)).float().cpu())
        ids.extend(batch_ids)
        if done % 100 == 0:
            print(f"{len(ids)}/{len(df)} images", flush=True)
    table = pd.DataFrame(torch.cat(logits).numpy(), columns=CROPS)
    table.insert(0, "id", ids)
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("teacher", nargs="?", default="runs/ladder-base", help="the teacher's run folder")
    p.add_argument("--batch-size", type=int, default=32, help="images per batch; each is five crops")
    p.add_argument("--num-workers", type=int, default=8)
    args = p.parse_args()

    device = pick_device("auto")
    run_cfg, model = load_run(args.teacher, device)
    df = load_manifest(run_cfg.manifest)
    table = five_crop_logits(model, df, device, args.batch_size, args.num_workers)

    out = Path(run_cfg.manifest).parent / f"teacher_logits_{run_cfg.run_id}.parquet"
    table.to_parquet(out, index=False)
    print(f"{len(table)} images, teacher {run_cfg.run_id}, written to {out}")


if __name__ == "__main__":
    main()
