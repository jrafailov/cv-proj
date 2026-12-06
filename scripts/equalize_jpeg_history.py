"""Give every image in a manifest the same compression history: one pass of JPEG quality 75.

    uv run python scripts/equalize_jpeg_history.py data/commfor_small/manifest_50000.parquet

Why. In CommunityForensics every JPEG arrives at quality 75, and most of them
are real photos, while most fakes arrive as PNG. A detector can learn "has the
trace of quality 75 means real". This script removes that difference so the
trace is in every image, real or fake.

What it does. An image whose original was a quality 75 JPEG is left as it is.
Every other image gets what it never had: its stored crop is compressed once
at quality 75 and saved again at quality 95, the same last step the first
group went through. The new files go to `images_q75/` beside the manifest, and
a second manifest, `<name>_q75.parquet`, has the same rows with `path` pointing
at the new file where there is one. All other columns still describe the
original.

The grid. JPEG works on 16x16 pixel blocks counted from the top left corner of
the image. The first group was compressed before it was cropped, so its blocks
start at the corner of the original, not of the crop. To match, each crop is
padded on the top and left by its crop offset modulo 16 before the quality 75
pass, and the padding is cut off afterwards.

A limit. The originals are not kept, so the pass runs on the stored crop,
which has already been saved once at quality 95. The first group saw quality
75 and then 95; the second sees 95, then 75, then 95.
"""

import argparse
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

QUALITY = 75
BLOCK = 16  # with 4:2:0 chroma, which Pillow uses at this quality, a JPEG block is 16x16 pixels


def equalize(source, target, crop_x, crop_y):
    """Save `source` to `target` after one pass of JPEG quality 75 on the original's block grid."""
    pixels = np.asarray(Image.open(source).convert("RGB"))
    left, top = crop_x % BLOCK, crop_y % BLOCK
    padded = np.pad(pixels, ((top, 0), (left, 0), (0, 0)), mode="edge")
    buffer = io.BytesIO()
    Image.fromarray(padded).save(buffer, format="JPEG", quality=QUALITY, subsampling=2)
    compressed = np.asarray(Image.open(buffer))
    Image.fromarray(compressed[top:, left:]).save(target, quality=95)


def equalize_row(job):
    equalize(*job)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()

    manifest_path = Path(args.manifest)
    root = manifest_path.parent
    (root / "images_q75").mkdir(exist_ok=True)
    manifest = pd.read_parquet(manifest_path)

    needs_pass = manifest["jpeg_quality"] != QUALITY  # true for PNG and the rest, where it is empty
    new_paths = manifest["path"].where(~needs_pass, "images_q75/" + manifest["id"] + ".jpg")
    jobs = [
        (root / old, root / new, crop_x, crop_y)
        for old, new, crop_x, crop_y in zip(
            manifest.loc[needs_pass, "path"], new_paths[needs_pass],
            manifest.loc[needs_pass, "crop_x"], manifest.loc[needs_pass, "crop_y"],
        )
    ]  # fmt: skip
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, _ in enumerate(pool.map(equalize_row, jobs, chunksize=200), start=1):
            if done % 10000 == 0:
                print(f"{done}/{len(jobs)}", flush=True)

    out = manifest_path.with_name(manifest_path.stem + "_q75.parquet")
    manifest.assign(path=new_paths).to_parquet(out, index=False)
    print(f"{len(jobs)} images given the pass, {len(manifest) - len(jobs)} left as they were: {out}")


if __name__ == "__main__":
    main()
