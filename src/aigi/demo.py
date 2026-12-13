"""P4: the demo from the proposal. One image, scored by all four model sizes, under each condition.

    uv run python -m aigi.demo path/to/image.jpg
    uv run python -m aigi.demo path/to/image.jpg --ladder open-images

Loads one real image and the four seed-0 checkpoints (Atto, Pico, Nano, Base)
of the chosen ladder (--ladder, default "plain", the 500K set; "open-images"
for the 500K-with-Open-Images set), scores it under all four damage conditions
through aigi.evaluate's own score() function (same transforms, same path real
evaluation uses), and prints one table: model x condition -> raw score and
P(fake).

The crop is built with aigi.build's own with_shared_history and resize_and_crop
(split="test", so a center crop, the same as every non-training image gets),
not an approximation of them, so the models see exactly what evaluation would
show them. Damage is then applied to that 256 crop, so this table is input
order, the same measure V1/D1 picked as primary.

Point this at the original file's own bytes, not a copy re-saved by another
tool. with_shared_history only recompresses an image that isn't already a
quality-75 JPEG; a re-save at a different quality (even one that looks
visually identical) can trigger that recompression where the real original
never would have, changing the scores.
"""

import argparse
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from aigi.build import resize_and_crop, with_shared_history
from aigi.degrade import CONDITIONS
from aigi.evaluate import load_run, score
from aigi.train import pick_device

LADDERS = {
    "plain": {
        "atto": "runs/big500k-atto-s0",
        "pico": "runs/big500k-pico-s0",
        "nano": "runs/big500k-nano-s0",
        "base": "runs/fix-big500k-base-s0-lr5e5",
    },
    "open-images": {
        "atto": "runs/big500koi-atto-s0",
        "pico": "runs/big500koi-pico-s0",
        "nano": "runs/big500koi-nano-s0",
        "base": "runs/big500koi-base-s0-lr5e5",
    },
}
DEFAULT_RUNS = LADDERS["plain"]
MODEL_ORDER = ["atto", "pico", "nano", "base"]


def run_demo(image_path, runs: dict = DEFAULT_RUNS, device_name: str = "auto", seed: int = 0) -> pd.DataFrame:
    device = pick_device(device_name)
    cfg = SimpleNamespace(seed=seed, batch_size=1, num_workers=0)

    raw = Path(image_path).read_bytes()
    img = with_shared_history(raw)
    cropped, _x, _y = resize_and_crop(img, image_id="demo", split="test", seed=seed)

    with tempfile.TemporaryDirectory() as tmp:
        crop_path = Path(tmp) / "demo_crop.jpg"
        cropped.save(crop_path, quality=95)
        df = pd.DataFrame({"id": ["demo"], "label": [0], "path": [str(crop_path)]})

        rows = []
        for model_name, run_dir in runs.items():
            run_cfg, model = load_run(run_dir, device)
            for condition in CONDITIONS:
                _, scores = score(model, df, condition, cfg, device)
                logit = float(scores[0])
                rows.append(
                    {
                        "model": model_name,
                        "condition": condition,
                        "score": logit,
                        "p_fake": float(torch.sigmoid(torch.tensor(logit))),
                    }
                )
    return pd.DataFrame(rows)


def main(argv=None) -> pd.DataFrame:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("image", help="path to one image")
    p.add_argument("--ladder", default="plain", choices=sorted(LADDERS), help="which ladder's weights to load")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    runs = LADDERS[args.ladder]
    for name, run_dir in runs.items():
        if not (Path(run_dir) / "checkpoint.pt").exists():
            tar = "weights_500k.tar" if args.ladder == "plain" else "weights_500k_open_images.tar"
            raise SystemExit(f"missing {run_dir}/checkpoint.pt for {name} — unpack {tar} in the repo root")

    table = run_demo(args.image, runs=runs, device_name=args.device, seed=args.seed)
    pivot = table.pivot(index="model", columns="condition", values="p_fake").reindex(MODEL_ORDER)
    print(f"P(fake) for {args.image}, {args.ladder} ladder, by model and condition:")
    print(pivot.round(3).to_string())
    return table


if __name__ == "__main__":
    main()
