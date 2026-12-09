"""Build the 500K training set with Open Images: Open Images photos in place of the same number of real train rows.

    uv run python scripts/make_commfor_500k_open_images.py

Why. The real train photos of the 500K set come from four sources (COCO, FFHQ,
LandscapesHQ and VISION). This set brings in a fifth and keeps the set's size,
its real/fake balance and its fakes, so a run on it differs from a 500K run
only in which real photos it sees:

    uv run python -m aigi.train configs/ladder_atto.yaml \
        manifest=data/v2_500k_oi/manifest_clean.parquet epochs=1 warmup_epochs=0.1

Selection. Every `*.jpg` under `--source`, in sorted order, whose short side is
at least 256 pixels becomes a real train row with the id `oi-<file stem>`. The
same number of real train rows of the 500K set is drawn at random with the seed
and left out. Fake rows and practice rows are the 500K set's own.

The photos are the validation set of Open Images: 41,620 `.jpg` files, unpacked
from the dataset's `validation.tar.gz` (12,844,530,798 bytes, at
https://open-images-dataset.s3.amazonaws.com/tar/validation.tar.gz) into
`data/originals/open_images/validation`. All 41,620 are at least 256 pixels on
the short side, so all are used. Pillow reads 51 of them as MPO, a JPEG with
more than one picture in it; `jpeg_quality` is left empty for those, as it is
for every file of the 500K manifest that is not a plain JPEG.

Preprocessing. The functions of scripts/rebuild_from_originals.py, as for every
other train image: one compression history, short side resized to 256, one
256x256 crop at a seeded position, saved as JPEG 95.

Output. `data/v2_500k_oi/images/<id>.jpg` and
`data/v2_500k_oi/manifest_clean.parquet`: the rows of the 500K manifest that are
kept, in their order, then the Open Images rows. It has as many rows as the
500K manifest and the same columns in the same order. If that manifest has the
columns that describe the original file and the crop corner, they are filled
for the Open Images rows from the photo files; if it does not, they are not
added. Paths are relative to the output folder.

A rerun keeps every image that exists and writes the manifest again.

Needs `data/v2_500k/` (written by make_commfor_500k.py), the images its
manifest points to, and the Open Images photos. Each folder has an option, for
a machine that keeps them elsewhere.
"""

import argparse
import io
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

from aigi.build import CROP, ORIGINAL_FILE_COLUMNS, crop_corner, describe_original
from rebuild_from_originals import resize_and_crop, with_shared_history

COLUMNS = ["id", "dataset", "split", "label", "generator", "architecture", "path"]


def process_photo(job):
    """Build the train image of one photo unless it exists. Returns the photo's manifest row,
    or None for a photo under 256 pixels on its short side."""
    file, out, seed, describe = job
    image_id = f"oi-{file.stem}"
    with Image.open(file) as img:
        if min(img.size) < CROP:
            return None
    row = {"id": image_id, "dataset": "open_images", "split": "train", "label": 0,
           "generator": "OpenImages", "architecture": "Real", "path": f"images/{image_id}.jpg"}  # fmt: skip
    target = out / row["path"]
    built = target.exists()
    if built and not describe:
        return row
    raw = file.read_bytes()
    if not built:
        crop, _, _ = resize_and_crop(with_shared_history(raw), image_id, "train", seed)
        # Written under a temporary name first, so an image that exists is always complete.
        unfinished = target.with_suffix(".tmp")
        crop.save(unfinished, format="JPEG", quality=95)
        unfinished.replace(target)
    if describe:
        described = describe_original(raw, Image.open(io.BytesIO(raw)))
        x, y = crop_corner(described["width"], described["height"], image_id, "train", seed)
        row.update(described, crop_x=x, crop_y=y)
    return row


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--big", default="data/v2_500k", help="the 500K set, written by make_commfor_500k.py")
    p.add_argument("--source", default="data/originals/open_images/validation", help="folder of the Open Images photos")
    p.add_argument("--out", default="data/v2_500k_oi")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6, help="photos processed at once")
    args = p.parse_args(argv)

    big_dir, out = Path(args.big), Path(args.out)
    if os.path.abspath(big_dir) == os.path.abspath(out):
        raise ValueError("--out is the 500K set's own folder, and its manifest would be replaced")
    big = pd.read_parquet(big_dir / "manifest_clean.parquet")
    describe = set(ORIGINAL_FILE_COLUMNS) <= set(big.columns)
    known = COLUMNS + (ORIGINAL_FILE_COLUMNS if describe else [])
    if set(big.columns) != set(known):
        raise ValueError(f"the 500K manifest's columns are not the ones this script writes: {sorted(set(big.columns) ^ set(known))}")

    (out / "images").mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.source).rglob("*.jpg"))
    jobs = [(file, out, args.seed, describe) for file in files]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for row in pool.map(process_photo, jobs, chunksize=200) if row is not None]
    if not rows:
        raise ValueError(f"no photo of at least {CROP} pixels on the short side under {args.source}")
    # The 500K manifest's column order and types. A column with no JPEG in it would otherwise have its own type.
    new = pd.DataFrame(rows)[list(big.columns)].astype(big.dtypes.to_dict())

    # Paths are relative to the manifest's folder, so the 500K set's images are reached through "..".
    big["path"] = [os.path.relpath(big_dir / path, out) for path in big["path"]]
    real_train = big[(big["split"] == "train") & (big["label"] == 0)]
    removed = real_train.sample(n=len(new), random_state=args.seed)
    manifest = pd.concat([big.drop(removed.index), new], ignore_index=True)
    if not manifest["id"].is_unique:
        raise ValueError("two rows have the same id")
    missing = sum(not (out / path).exists() for path in manifest["path"])
    if missing:
        raise ValueError(f"{missing} image files are missing")
    # Written under a temporary name first, so a manifest that exists is always complete.
    (out / "manifest.tmp").unlink(missing_ok=True)
    manifest.to_parquet(out / "manifest.tmp", index=False)
    (out / "manifest.tmp").replace(out / "manifest_clean.parquet")
    print(len(files), "Open Images files,", len(new), "used")
    print(manifest.groupby(["split", "label"]).size().to_string())
    train = manifest[manifest["split"] == "train"]
    print(train[train["label"] == 0].groupby("generator").size().to_string())


if __name__ == "__main__":
    main()
