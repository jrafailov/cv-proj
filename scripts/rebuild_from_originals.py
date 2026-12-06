"""Rebuild a dataset's images from the original files, with the three fixes of Dec 5.

    uv run python scripts/rebuild_from_originals.py commfor_small
    uv run python scripts/rebuild_from_originals.py commfor_eval
    uv run python scripts/rebuild_from_originals.py openfake

Reads the original parquet files under `data/originals/<dataset>/` and the
first manifest of that dataset, and writes the same images again, preprocessed
a different way, under `data/v2/<dataset>/`. The rows, ids, splits and labels
do not change, so results on the two versions compare image for image.

What changed, in the order the steps run on each original:

1. One compression history. An original that is not already a JPEG at quality
   75 is compressed once at quality 75. In these datasets every JPEG arrives at
   quality 75 and most of them are real photos, so without this step a detector
   can learn the trace of that compression as a sign of "real".
2. Damage on the whole image. Each condition (clean, jpeg50, downscale, social)
   is applied to the full-size image, as a platform would, and the result is
   stored. The first version damaged the stored 256 crop, where the social
   condition's 1080-pixel cap never applied.
3. Resize, then crop. The image is resized so its short side is 256 pixels, and
   one 256x256 crop is cut from that: at a seeded random position for train
   images, the center for all others. The first version cropped at native
   resolution, which showed a small patch of a large image.

Each crop is saved as JPEG 95, as before.

Output. `images/<condition>/<id>.jpg` and one `manifest_<condition>.parquet`
per condition. Train images exist only in the clean condition, since training
applies its own damage. In these manifests `crop_x` and `crop_y` are the crop's
corner in the resized clean image; the other columns still describe the
original. The social condition caps the image at 1080 pixels before the resize,
so its own corner can differ from that by a pixel or two.
To score a damaged condition, read its manifest with no further damage.

Every original is checked against the `sha256` in the first manifest, so a row
that does not line up stops the run.
"""

import argparse
import hashlib
import io
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from aigi import degrade
from make_commfor_eval import estimate_jpeg_quality

SIDE = 256
SHARED_QUALITY = 75
CONDITIONS = ["clean", "jpeg50", "downscale", "social"]
# dataset: (first manifest, original file name from its number, image column, workers)
DATASETS = {
    "commfor_small": ("data/commfor_small/manifest_50000.parquet", "data/HFCF_small_{}.parquet", "image_data", 4),
    "commfor_eval": ("data/commfor_eval/manifest.parquet", "data/CompEval-{:05d}-of-00413.parquet", "image_data", 8),
    "openfake": ("data/openfake/manifest.parquet", "core/test-{:05d}-of-00013.parquet", "image", 8),
}


def with_shared_history(raw):
    """Decode an original. Unless it is already a quality 75 JPEG, compress it once at that quality."""
    img = Image.open(io.BytesIO(raw))
    is_shared = img.format in ("JPEG", "MPO") and estimate_jpeg_quality(img) == SHARED_QUALITY
    img = img.convert("RGB")
    return img if is_shared else degrade._jpeg(img, quality=SHARED_QUALITY, subsampling=2)


def resize_and_crop(img, image_id, split, seed):
    """Short side to 256, then one 256x256 crop. Returns the crop and its corner."""
    width, height = img.size
    scale = SIDE / min(width, height)
    new_width, new_height = max(SIDE, round(width * scale)), max(SIDE, round(height * scale))
    img = img.resize((new_width, new_height), Image.Resampling.BILINEAR)
    if split == "train":
        rng = random.Random(f"{seed}-{image_id}")
        x, y = rng.randint(0, new_width - SIDE), rng.randint(0, new_height - SIDE)
    else:
        x, y = (new_width - SIDE) // 2, (new_height - SIDE) // 2
    return img.crop((x, y, x + SIDE, y + SIDE)), x, y


def conditions_for(split):
    return ["clean"] if split == "train" else CONDITIONS


def process_file(job):
    """Rebuild the wanted rows of one original parquet file. Returns one record per row."""
    file_path, column, wanted, out, seed = job
    part_path = out / "parts" / f"{file_path.stem}.parquet"
    if part_path.exists():
        return pd.read_parquet(part_path)

    records = []
    # A file of commfor_small is one 4 GB block. Mapping the file and taking 16 rows at a
    # time keeps a worker under 3 GB; reading the block whole ran two workers out of memory.
    parquet = pq.ParquetFile(file_path, memory_map=True, pre_buffer=False)
    row_no = 0
    for batch in parquet.iter_batches(batch_size=16, columns=[column]):
        for value in batch.column(column):
            row_no += 1
            if row_no - 1 not in wanted:
                continue
            image_id, split, sha256 = wanted[row_no - 1]
            raw = value["bytes"].as_py() if column == "image" else value.as_py()
            if hashlib.sha256(raw).hexdigest() != sha256:
                raise ValueError(f"{image_id}: the original does not match the first manifest")
            base = with_shared_history(raw)
            for condition in conditions_for(split):
                damaged = degrade.apply(condition, base, seed=seed)
                crop, x, y = resize_and_crop(damaged, image_id, split, seed)
                crop.save(out / "images" / condition / f"{image_id}.jpg", quality=95)
                if condition == "clean":  # the corner that goes in the manifest
                    records.append({"id": image_id, "crop_x": x, "crop_y": y})
    # Written under a temporary name first, so a part file that exists is always complete.
    unfinished = part_path.with_suffix(".tmp")
    pd.DataFrame(records).to_parquet(unfinished, index=False)
    unfinished.replace(part_path)
    return pd.DataFrame(records)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=DATASETS)
    p.add_argument("--originals", default="data/originals")
    p.add_argument("--out", default="data/v2")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, help="files processed at once")
    args = p.parse_args()

    manifest_path, file_pattern, column, default_workers = DATASETS[args.dataset]
    out = Path(args.out) / args.dataset
    for condition in CONDITIONS:
        (out / "images" / condition).mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(exist_ok=True)

    # An id ends in the number of the image's parquet file and its row in that file.
    first = pd.read_parquet(manifest_path)
    numbers = first["id"].str.extract(r"-(\d+)-(\d+)$").astype(int)
    first = first.assign(file=numbers[0], row=numbers[1])
    jobs = []
    for file_no, rows in first.groupby("file"):
        file_path = Path(args.originals) / args.dataset / file_pattern.format(file_no)
        wanted = dict(zip(rows["row"], zip(rows["id"], rows["split"], rows["sha256"])))
        jobs.append((file_path, column, wanted, out, args.seed))
    print(f"{len(first)} images in {len(jobs)} files", flush=True)

    parts = []
    with ProcessPoolExecutor(max_workers=args.workers or default_workers) as pool:
        for done, part in enumerate(pool.map(process_file, jobs), start=1):
            parts.append(part)
            if done % 10 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] files", flush=True)

    crops = pd.concat(parts).set_index("id")
    if set(crops.index) != set(first["id"]):
        raise ValueError("the rebuilt images are not the rows of the first manifest")
    rebuilt = first.drop(columns=["file", "row", "crop_x", "crop_y"]).join(crops, on="id")
    rebuilt = rebuilt[[c for c in first.columns if c not in ("file", "row")]]
    for condition in CONDITIONS:
        rows = rebuilt if condition == "clean" else rebuilt[rebuilt["split"] != "train"]
        rows = rows.assign(path="images/" + condition + "/" + rows["id"] + ".jpg")
        rows.to_parquet(out / f"manifest_{condition}.parquet", index=False)
        print(f"manifest_{condition}.parquet: {len(rows)} images")


if __name__ == "__main__":
    main()
