"""P4: the demo from the proposal. One image, scored by all four model sizes, under each condition.

    uv run python -m aigi.demo path/to/image.jpg

Loads one real image and the four seed-0, 500K-ladder checkpoints (Atto, Pico,
Nano, Base), scores it under all four damage conditions through aigi.evaluate's
own score() function (same transforms, same path real evaluation uses), and
prints one table: model x condition -> raw score and P(fake).
"""

import argparse
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
from PIL import Image

from aigi.degrade import CONDITIONS
from aigi.evaluate import load_run, score
from aigi.train import pick_device

DEFAULT_RUNS = {
    "atto": "runs/big500k-atto-s0",
    "pico": "runs/big500k-pico-s0",
    "nano": "runs/big500k-nano-s0",
    "base": "runs/fix-big500k-base-s0-lr5e5",
}
MODEL_ORDER = ["atto", "pico", "nano", "base"]
CROP_SIZE = 256


def _resize_to_crop(img: Image.Image, size: int = CROP_SIZE) -> Image.Image:
    """Shorter side to `size`, then center-crop, the way the rebuilt data is stored.

    aigi.evaluate's score() only center-crops to 224, assuming its input is already
    a stored 256 crop. Any other image (e.g. a raw original) needs this step first,
    or CenterCrop(224) cuts a tiny, unrepresentative patch instead of the properly
    scaled view the models were trained on.
    """
    w, h = img.size
    scale = size / min(w, h)
    img = img.resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def run_demo(image_path, runs: dict = DEFAULT_RUNS, device_name: str = "auto", seed: int = 0) -> pd.DataFrame:
    device = pick_device(device_name)
    cfg = SimpleNamespace(seed=seed, batch_size=1, num_workers=0)

    with Image.open(image_path) as img:
        cropped = _resize_to_crop(img.convert("RGB"))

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
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    for name, run_dir in DEFAULT_RUNS.items():
        if not (Path(run_dir) / "checkpoint.pt").exists():
            raise SystemExit(f"missing {run_dir}/checkpoint.pt for {name} — unpack weights_500k.tar in the repo root")

    table = run_demo(args.image, device_name=args.device, seed=args.seed)
    pivot = table.pivot(index="model", columns="condition", values="p_fake").reindex(MODEL_ORDER)
    print(f"P(fake) for {args.image}, by model and condition:")
    print(pivot.round(3).to_string())
    return table


if __name__ == "__main__":
    main()
