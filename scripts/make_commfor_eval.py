"""Build the CommunityForensics-Eval test set: center crops plus a manifest.

    uv run python scripts/make_commfor_eval.py [--out data/commfor_eval]

Writes `images/<id>.jpg`, `manifest.parquet` and `skipped.parquet` into --out.
The whole dataset is used: 51,836 images, half real and half fake, from 21
generators. Every row of the manifest has split "test".

Row ids. An image's id is `cfe-<file>-<row>`: the number of its parquet file and
its row in that file, at the pinned REVISION of the dataset.

Preprocessing. One center crop at native resolution, saved as JPEG 95. The crop
is 256 pixels on a side, or the whole side where the image has 224 to 255
pixels there (all 1,000 GALIP fakes are 224x224). Images under 224 on a side,
and images that fail to decode, are left out and listed in `skipped.parquet`
with the reason. `width`, `height`, `bytes`, `orig_format`, `jpeg_quality`,
`has_exif` and `sha256` in the manifest describe the original, not the crop.

Columns. The manifest has the training manifest's columns plus `real_source`.
`generator` and `architecture` are the dataset's `model_name` and
`architecture`. The dataset pairs each generator's fakes with a set of reals,
so for a real these two columns name the generator it is paired with, and
`real_source` says where the real came from (LAION, RAISE, coco, imagenet, ffhq).

Cost. 413 parquet files, 206 GB. 172 GB of that is the 8,000 RAISE camera
photos, stored as 22 MB TIFFs. Each file is downloaded whole, cropped, then
deleted, so the output is about 1.5 GB. A rerun skips the files it has finished.
"""

import argparse
import hashlib
import io
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import disable_progress_bars
from PIL import Image

REPO = "OwensLab/CommunityForensics-Eval"
REVISION = "7d4a74a88d2cac93b513c0853bf92c260eaceea0"
N_FILES = 413
CROP = 256
MIN_SIDE = 224
COLUMNS = ["image_data", "label", "model_name", "architecture", "real_source"]

# The luminance quantization table of the JPEG standard. An encoder at quality q
# scales this table, so a file's own table tells us q.
STANDARD_LUMINANCE = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]  # fmt: skip


def file_name(file_no):
    return f"data/CompEval-{file_no:05d}-of-{N_FILES:05d}.parquet"


def luminance_table_sum(quality):
    """The sum of the luminance table libjpeg writes at this quality setting."""
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality
    return sum(min(max((entry * scale + 50) // 100, 1), 255) for entry in STANDARD_LUMINANCE)


def estimate_jpeg_quality(img):
    """The quality setting whose luminance table is closest to this JPEG's."""
    table_sum = sum(img.quantization[0])
    return min(range(1, 101), key=lambda quality: abs(luminance_table_sum(quality) - table_sum))


def crop_and_save(raw, path):
    """Save the center crop of one original. Returns the manifest fields that describe it."""
    img = Image.open(io.BytesIO(raw))
    width, height = img.size
    if min(width, height) < MIN_SIDE:
        raise ValueError(f"{width}x{height} is under {MIN_SIDE}")
    crop_width, crop_height = min(width, CROP), min(height, CROP)
    x = (width - crop_width) // 2
    y = (height - crop_height) // 2
    img.crop((x, y, x + crop_width, y + crop_height)).convert("RGB").save(path, quality=95)
    return {
        "orig_format": img.format,
        "width": width,
        "height": height,
        "bytes": len(raw),
        "jpeg_quality": estimate_jpeg_quality(img) if img.format in ("JPEG", "MPO") else None,
        "has_exif": len(img.getexif()) > 0,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "crop_x": x,
        "crop_y": y,
    }


def preprocess(raw, image_id, meta, out):
    """One image's row: its manifest fields, or a `skip_reason` if it was left out."""
    record = {
        "id": image_id,
        "dataset": "commfor_eval",
        "split": "test",
        "label": meta["label"],
        "generator": meta["model_name"],
        "architecture": meta["architecture"],
        "real_source": meta["real_source"],
        "skip_reason": None,
    }
    path = Path("images") / f"{image_id}.jpg"
    try:
        record.update(crop_and_save(raw, out / path))
        record["path"] = str(path)
    except Exception as error:  # one bad image must not stop a 206 GB run
        record["skip_reason"] = str(error)
    return record


def process_file(file_no, out):
    """Download one parquet file, preprocess every row, and save the rows as a part file."""
    part_path = out / "parts" / f"{file_no:03d}.parquet"
    if part_path.exists():
        return f"file {file_no}: already done"

    records = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        local = hf_hub_download(
            REPO, file_name(file_no), repo_type="dataset", revision=REVISION, local_dir=tmp
        )
        # One row group (25 images) at a time. `iter_batches` over the whole file keeps
        # every row group it has read in memory, which is 2.7 GB for a file of camera TIFFs.
        parquet = pq.ParquetFile(local)
        for group in range(parquet.num_row_groups):
            for meta in parquet.read_row_group(group, columns=COLUMNS).to_pylist():
                image_id = f"cfe-{file_no:03d}-{len(records):03d}"
                records.append(preprocess(meta.pop("image_data"), image_id, meta, out))
    # Written under a temporary name first, so a part file that exists is always complete.
    unfinished = part_path.with_suffix(".tmp")
    pd.DataFrame(records).to_parquet(unfinished, index=False)
    unfinished.replace(part_path)
    return f"file {file_no}: {len(records)} images"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/commfor_eval")
    p.add_argument("--files", type=int, nargs="+", help="only these file numbers, for a trial run")
    # Two, not more: a file of camera TIFFs takes several GB of memory while it is read.
    p.add_argument("--workers", type=int, default=2, help="files downloaded and cropped at once")
    args = p.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(exist_ok=True)
    disable_progress_bars()
    # Some RAISE TIFFs have a damaged metadata tag. Their pixels decode normally.
    warnings.filterwarnings("ignore", message="Tag data larger than file")
    warnings.filterwarnings("ignore", message="Truncated File Read")

    file_nos = args.files or range(N_FILES)
    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(process_file, file_no, out) for file_no in file_nos]
        for done, job in enumerate(jobs, start=1):
            result = job.result()
            minutes = (time.time() - start) / 60
            print(f"[{done}/{len(jobs)}] {result}  ({minutes:.0f} min)", flush=True)

    rows = pd.concat(pd.read_parquet(out / "parts" / f"{f:03d}.parquet") for f in file_nos)
    is_skipped = rows["skip_reason"].notna()
    skipped = rows.loc[is_skipped, ["id", "label", "generator", "real_source", "skip_reason"]]
    skipped.to_parquet(out / "skipped.parquet", index=False)

    manifest = rows[~is_skipped].drop(columns="skip_reason").sort_values("id").reset_index(drop=True)
    int_columns = ["label", "width", "height", "bytes", "crop_x", "crop_y"]
    manifest = manifest.astype({column: int for column in int_columns})
    manifest = manifest[[c for c in manifest.columns if c != "path"] + ["path"]]
    manifest.to_parquet(out / "manifest.parquet", index=False)
    n_fake = int(manifest["label"].sum())
    print(f"manifest.parquet: {len(manifest) - n_fake} real, {n_fake} fake, {len(skipped)} skipped")


if __name__ == "__main__":
    main()
