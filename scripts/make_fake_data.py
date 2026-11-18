"""Build a stand-in dataset so the skeleton runs before the real subset exists.

    uv run python scripts/make_fake_data.py [--n 200] [--out data/fake]

Reals are smooth random color fields; fakes are the same plus a faint periodic
pattern, a crude version of generator upsampling artifacts. A working pipeline
should score well above 0.5 AUROC on clean images. Every image is a 256 crop
saved as JPEG 95, like the real preprocessing, with a manifest in the agreed
column format.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def make_image(rng, fake):
    coarse = rng.uniform(0, 255, size=(8, 8, 3)).astype(np.uint8)
    img = np.asarray(Image.fromarray(coarse).resize((256, 256), Image.Resampling.BICUBIC), float)
    img += rng.normal(0, 6, img.shape)
    if fake:
        yy, xx = np.mgrid[0:256, 0:256]
        img += 6 * np.sin(np.pi * xx / 2)[..., None] * np.sin(np.pi * yy / 2)[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200, help="total images, half real and half fake")
    p.add_argument("--practice-frac", type=float, default=0.2)
    p.add_argument("--out", default="data/fake")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows = []
    for i in range(args.n):
        label = i % 2
        path = Path("images") / f"{i:05d}.jpg"
        make_image(rng, fake=bool(label)).save(out / path, quality=95)
        rows.append({"id": f"fake-{i:05d}", "label": label, "path": str(path)})
    df = pd.DataFrame(rows)
    practice = rng.random(len(df)) < args.practice_frac
    df.insert(1, "split", np.where(practice, "practice", "train"))
    df.insert(1, "dataset", "fake")
    df.to_parquet(out / "manifest.parquet", index=False)
    print(f"wrote {len(df)} images to {out} ({practice.sum()} practice)")


if __name__ == "__main__":
    main()
