"""Rebuild the 50K training set so that real and fake images are shrunk by the same factors.

    uv run python scripts/rebuild_matched_shrink.py

Why. scripts/rebuild_from_originals.py resizes each image so its short side is
256, so an image is shrunk by its short side divided by 256. In the 50K
training set that factor differs by label: of the images shrunk by 1 (not at
all), 99.5% are fakes, and of those shrunk by 4 or more, about 90% are reals.
scripts/shrink_factor_direct.py shows the trained models use it. Here the
factor is set per image and is the same in both classes.

Method. Every image gets a factor of 1 or 2. A square of side 256 x factor is
cut from the original at native resolution and resized to 256 x 256. An
original whose short side is under 512 can only take factor 1. In each split
and each label, exactly half of the images get factor 1: the ones that can
only take 1, and enough of the others, drawn with the seed, to reach half.
So the factor alone cannot separate the labels.

Everything else follows scripts/rebuild_from_originals.py: the shared quality
75 JPEG pass at native resolution, a seeded random square for train images and
the center square for practice images, each result saved as JPEG 95.

Output. `<out>/commfor_small/images/clean/<id>.jpg` and
`manifest_clean.parquet`, with the rows, ids, splits and labels of the first
manifest. `crop_x` and `crop_y` are the square's corner in the original, and
`shrink` is the factor. Only the clean condition is built. A rerun skips the
original files it has finished.

Needs the first manifest `data/commfor_small/manifest_50000.parquet` and the
original files under `data/originals/commfor_small/`.
"""

import argparse
import hashlib
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from aigi.build import CROP as SIDE
from rebuild_from_originals import DATASETS, with_shared_history

DATASET = "commfor_small"
FACTORS = (1, 2)


def assign_factors(first, seed):
    """A factor of 1 or 2 per image, with exactly half at 1 in every split and label."""
    short = first[["width", "height"]].min(axis=1)
    factor = pd.Series(2, index=first.index)
    for (split, label), rows in first.groupby(["split", "label"]):
        forced = rows.index[short[rows.index] < SIDE * 2]
        free = rows.index[short[rows.index] >= SIDE * 2]
        want = len(rows) // 2 - len(forced)
        if want < 0:
            raise ValueError(f"{split} label {label}: more than half the images can only take factor 1")
        rng = random.Random(f"{seed}-{split}-{label}")
        drawn = rng.sample(sorted(free, key=lambda i: first.at[i, "id"]), want)
        factor[forced] = 1
        factor[drawn] = 1
    return factor


def cut(img, image_id, split, factor, seed):
    """A square of side 256 x factor from the original, resized to 256. Returns it and its corner."""
    width, height = img.size
    side = SIDE * factor
    if split == "train":
        rng = random.Random(f"{seed}-{image_id}")
        x, y = rng.randint(0, width - side), rng.randint(0, height - side)
    else:
        x, y = (width - side) // 2, (height - side) // 2
    square = img.crop((x, y, x + side, y + side))
    if factor != 1:
        square = square.resize((SIDE, SIDE), Image.Resampling.BILINEAR)
    return square, x, y


def process_file(job):
    """Rebuild the wanted rows of one original parquet file. Returns one record per row."""
    file_path, column, wanted, out, seed = job
    part_path = out / "parts" / f"{file_path.stem}.parquet"
    if part_path.exists():
        return pd.read_parquet(part_path)

    records = []
    parquet = pq.ParquetFile(file_path, memory_map=True, pre_buffer=False)
    row_no = 0
    for batch in parquet.iter_batches(batch_size=16, columns=[column]):
        for value in batch.column(column):
            row_no += 1
            if row_no - 1 not in wanted:
                continue
            image_id, split, sha256, factor = wanted[row_no - 1]
            raw = value.as_py()
            if hashlib.sha256(raw).hexdigest() != sha256:
                raise ValueError(f"{image_id}: the original does not match the first manifest")
            square, x, y = cut(with_shared_history(raw), image_id, split, factor, seed)
            square.save(out / "images" / "clean" / f"{image_id}.jpg", quality=95)
            records.append({"id": image_id, "crop_x": x, "crop_y": y, "shrink": factor})
    unfinished = part_path.with_suffix(".tmp")
    pd.DataFrame(records).to_parquet(unfinished, index=False)
    unfinished.replace(part_path)
    return pd.DataFrame(records)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--originals", default="data/originals")
    p.add_argument("--out", default="data/v2_matched")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4, help="files processed at once")
    p.add_argument("--max-files", type=int, help="stop after this many original files, for a trial run")
    args = p.parse_args()

    manifest_path, file_pattern, column, _ = DATASETS[DATASET]
    out = Path(args.out) / DATASET
    (out / "images" / "clean").mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(exist_ok=True)

    first = pd.read_parquet(manifest_path)
    first = first.assign(factor=assign_factors(first, args.seed))
    print(first.groupby(["split", "label"])["factor"].value_counts().unstack().to_string(), flush=True)

    numbers = first["id"].str.extract(r"-(\d+)-(\d+)$").astype(int)
    first = first.assign(file=numbers[0], row=numbers[1])
    jobs = []
    for file_no, rows in first.groupby("file"):
        file_path = Path(args.originals) / DATASET / file_pattern.format(file_no)
        wanted = dict(zip(rows["row"], zip(rows["id"], rows["split"], rows["sha256"], rows["factor"])))
        jobs.append((file_path, column, wanted, out, args.seed))
    jobs = jobs[: args.max_files]
    print(f"{len(first)} images in {len(jobs)} files", flush=True)

    parts = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, part in enumerate(pool.map(process_file, jobs), start=1):
            parts.append(part)
            if done % 10 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] files", flush=True)
    if args.max_files:
        print(f"trial run: {sum(len(part) for part in parts)} images built, no manifest written")
        return

    crops = pd.concat(parts).set_index("id")
    if set(crops.index) != set(first["id"]):
        raise ValueError("the rebuilt images are not the rows of the first manifest")
    rebuilt = first.drop(columns=["file", "row", "factor", "crop_x", "crop_y"]).join(crops, on="id")
    if not (rebuilt["shrink"] == first["factor"]).all():
        raise ValueError("a built image does not have its assigned factor")
    rebuilt = rebuilt.assign(path="images/clean/" + rebuilt["id"] + ".jpg")
    rebuilt.to_parquet(out / "manifest_clean.parquet", index=False)
    print(f"manifest_clean.parquet: {len(rebuilt)} images")


if __name__ == "__main__":
    main()
