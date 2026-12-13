"""Build training crops from the Dual Data Alignment training set, where each fake has its photo's size.

    uv run python scripts/build_dda_pairs.py resized
    uv run python scripts/build_dda_pairs.py native

The set (Chen et al., NeurIPS 2025, Hugging Face Junwei-Xi/DDA-Training-Set) holds
118,287 MSCOCO train2017 photos as PNG and, under the same file name, one fake per
photo: the photo passed through the Stable Diffusion 2.1 autoencoder with no
diffusion steps. A photo and its fake have the same width and height, so image
size and the amount of shrinking cannot separate the labels.

Steps on each pair, the same for the photo and the fake unless said:

1. The fake only: one JPEG pass at the quality of its photo's original file, read
   from `MSCOCO_train2017.json` of the paper's repository. The paper's training code
   does this so the pair has the same compression history.
2. The shared quality 75 JPEG pass of scripts/rebuild_from_originals.py.
3. One 256x256 crop, at the same place in the photo and in the fake: a seeded
   random position for train pairs, the center for practice pairs.
   `resized`: the image is first resized so its short side is 256, as in
   scripts/rebuild_from_originals.py.
   `native`: no resize; the crop is cut at the original resolution, as the paper
   trains.

Each crop is saved as JPEG 95. Pairs whose short side is under 256 are left out.
`--practice` pairs, drawn with the seed, form the practice split; a photo and its
fake are always in the same split.

Output. `<out>/<variant>/images/clean/<id>.jpg` and `manifest_clean.parquet` with
`id`, `split`, `label`, `path`, `coco_file`, `width`, `height`, `jpeg_quality`,
`crop_x`, `crop_y`. Only the clean condition is built. A rerun skips finished chunks.
"""

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image, PngImagePlugin

from aigi import degrade

# A few of the set's PNG files carry a text chunk (a color profile) larger than Pillow's
# default limit of 1 MB, and Pillow refuses to open them. The chunk is not used here.
PngImagePlugin.MAX_TEXT_CHUNK = 64 * 1024 * 1024

SIDE = 256
SHARED_QUALITY = 75
FOLDERS = {0: "real", 1: "sd2.0"}  # label: folder in the unpacked set
NAMES = {0: "real", 1: "fake"}


def build_pair(name, split, quality, source, out, variant, seed):
    """Both crops of one pair. Returns two manifest rows, or none if the pair is too small."""
    images = {label: Image.open(source / folder / name).convert("RGB") for label, folder in FOLDERS.items()}
    width, height = images[0].size
    if images[1].size != (width, height):
        raise ValueError(f"{name}: the fake is not the size of the photo")
    if min(width, height) < SIDE:
        return []
    images[1] = degrade._jpeg(images[1], quality=quality, subsampling=2)
    if variant == "resized":
        scale = SIDE / min(width, height)
        crop_w, crop_h = max(SIDE, round(width * scale)), max(SIDE, round(height * scale))
    else:
        crop_w, crop_h = width, height
    if split == "train":
        rng = random.Random(f"{seed}-{name}")
        x, y = rng.randint(0, crop_w - SIDE), rng.randint(0, crop_h - SIDE)
    else:
        x, y = (crop_w - SIDE) // 2, (crop_h - SIDE) // 2
    rows = []
    for label, img in images.items():
        img = degrade._jpeg(img, quality=SHARED_QUALITY, subsampling=2)
        if variant == "resized":
            img = img.resize((crop_w, crop_h), Image.Resampling.BILINEAR)
        image_id = f"dda-{Path(name).stem}-{NAMES[label]}"
        rows.append(
            {"id": image_id, "split": split, "label": label, "path": f"images/clean/{image_id}.jpg",
             "coco_file": name, "width": width, "height": height, "jpeg_quality": quality,
             "crop_x": x, "crop_y": y}  # fmt: skip
        )
        img.crop((x, y, x + SIDE, y + SIDE)).save(out / rows[-1]["path"], quality=95)
    return rows


def build_chunk(job):
    """Build one chunk of pairs. Returns its manifest rows."""
    number, pairs, source, out, variant, seed = job
    part = out / "parts" / f"{number:04d}.parquet"
    if part.exists():
        return pd.read_parquet(part)
    rows = []
    for name, split, quality in pairs:
        rows += build_pair(name, split, quality, source, out, variant, seed)
    unfinished = part.with_suffix(".tmp")
    pd.DataFrame(rows).to_parquet(unfinished, index=False)
    unfinished.replace(part)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("variant", choices=["resized", "native"])
    p.add_argument("--source", default="data/originals/dda_coco_train/extracted/DDA-Training-Set")
    p.add_argument("--qualities", default="data/originals/dda_coco_train/MSCOCO_train2017.json")
    p.add_argument("--out", default="data/dda_pairs")
    p.add_argument("--practice", type=int, default=1251, help="pairs in the practice split")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--max-pairs", type=int, help="build only this many pairs, for a trial run")
    args = p.parse_args()

    source, out = Path(args.source), Path(args.out) / args.variant
    (out / "images" / "clean").mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(exist_ok=True)

    qualities = json.load(open(args.qualities))
    names = sorted(n for n in qualities if (source / "real" / n).exists() and (source / "sd2.0" / n).exists())
    print(f"{len(names)} pairs with a quality, a photo and a fake", flush=True)
    practice = set(random.Random(args.seed).sample(names, args.practice))
    pairs = [(n, "practice" if n in practice else "train", int(qualities[n])) for n in names][: args.max_pairs]
    chunks = [pairs[i : i + 500] for i in range(0, len(pairs), 500)]
    jobs = [(i, chunk, source, out, args.variant, args.seed) for i, chunk in enumerate(chunks)]

    parts = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, part in enumerate(pool.map(build_chunk, jobs), start=1):
            parts.append(part)
            if done % 20 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] chunks", flush=True)
    manifest = pd.concat(parts, ignore_index=True)
    if args.max_pairs:
        print(f"trial run: {len(manifest)} images built, no manifest written")
        return
    manifest.to_parquet(out / "manifest_clean.parquet", index=False)
    print(manifest.groupby(["split", "label"]).size().to_string())
    print(f"manifest_clean.parquet: {len(manifest)} images, {len(pairs) - len(manifest) // 2} pairs left out as too small")


if __name__ == "__main__":
    main()
