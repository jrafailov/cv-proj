"""Build training subsets of CommunityForensics-Small: 256 crops plus a manifest.

    uv run python scripts/make_commfor_subset.py --n 1000
    uv run python scripts/make_commfor_subset.py --n 1000 50000   # one pass, two manifests

Writes `images/<id>.jpg` and one `manifest_<n>.parquet` per size into --out.

Selection. Half of each subset is real and half is fake. Fakes are split across
`architecture` and reals across their source in proportion to the full dataset.
Images under 256 pixels on a side are left out. Within each group the rows are
shuffled once with the seed and a subset takes the first k, so subsets of
different sizes share their images. Every 20th row of that order is the practice
split (5%).

Row ids. An image's id is `cfs-<file>-<row>`: the number of its parquet file and
its row in that file, at the pinned REVISION of the dataset.

Preprocessing. One 256x256 crop at native resolution, at a seeded random
position for train images and the center for practice images, saved as JPEG 95.
`width`, `height`, `bytes`, `orig_format`, `jpeg_quality`, `has_exif` and
`sha256` in the manifest describe the original, not the crop.

Cost. Each parquet file is one 1-4 GB block, so a file is downloaded whole to
read any row of it, then deleted. A subset of 1,000 already touches nearly all
186 files (260 GB), which takes about 1.5 hours at 45 MB/s. A rerun skips a
file whose rows are already built, also when it asks for a smaller subset than
an earlier run did. Asking for a larger one downloads every file again, so
build every size you need in one call.
"""

import argparse
import hashlib
import io
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from huggingface_hub.utils import disable_progress_bars
from PIL import Image

REPO = "OwensLab/CommunityForensics-Small"
REVISION = "6c539a534c07917307c381f5af4053c6091b5278"
N_FILES = 186
CROP = 256
PRACTICE_EVERY = 20

# The luminance quantization table of the JPEG standard. An encoder at quality q
# scales this table, so a file's own table tells us q.
STANDARD_LUMINANCE = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]  # fmt: skip


def file_name(file_no):
    return f"data/HFCF_small_{file_no}.parquet"


def build_index():
    """One row per image in the dataset, from the small columns only (no image bytes)."""
    fs = HfFileSystem()
    columns = ["label", "architecture", "model_name", "resolution"]
    tables = []
    for file_no in range(N_FILES):
        with fs.open(f"datasets/{REPO}@{REVISION}/{file_name(file_no)}") as f:
            df = pq.read_table(f, columns=columns).to_pandas()
        df["file"] = file_no
        df["row"] = np.arange(len(df))
        tables.append(df)
        print(f"index: file {file_no + 1}/{N_FILES}", end="\r", flush=True)
    print()
    index = pd.concat(tables, ignore_index=True)
    index["width"] = index["resolution"].str[0]
    index["height"] = index["resolution"].str[1]
    index["id"] = [f"cfs-{f:03d}-{r:04d}" for f, r in zip(index["file"], index["row"])]
    # A real's `architecture` is just "Real"; its source is in `model_name`.
    index["group"] = index["architecture"].where(index["label"] == 1, index["model_name"])
    return index.drop(columns="resolution")


def proportional_counts(group_sizes, total):
    """Split `total` across the groups in proportion to their sizes, summing exactly to `total`."""
    exact = group_sizes / group_sizes.sum() * total
    counts = np.floor(exact).astype(int)
    leftover = total - counts.sum()
    counts[(exact - counts).nlargest(leftover).index] += 1
    return counts


def select(index, n, seed):
    """The rows of an n-image subset, with their split."""
    eligible = index[index[["width", "height"]].min(axis=1) >= CROP]
    chosen = []
    for label in (0, 1):
        pool = eligible[eligible["label"] == label]
        counts = proportional_counts(pool["group"].value_counts(), n // 2)
        for group, k in counts.items():
            rows = pool[pool["group"] == group].sample(frac=1, random_state=seed).head(k)
            is_practice = np.arange(k) % PRACTICE_EVERY == PRACTICE_EVERY // 2
            chosen.append(rows.assign(split=np.where(is_practice, "practice", "train")))
    return pd.concat(chosen, ignore_index=True)


def luminance_table_sum(quality):
    """The sum of the luminance table libjpeg writes at this quality setting."""
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality
    return sum(min(max((entry * scale + 50) // 100, 1), 255) for entry in STANDARD_LUMINANCE)


def estimate_jpeg_quality(img):
    """The quality setting whose luminance table is closest to this JPEG's."""
    table_sum = sum(img.quantization[0])
    return min(range(1, 101), key=lambda quality: abs(luminance_table_sum(quality) - table_sum))


def preprocess(raw, row, out, seed):
    """Crop one original and save it. Returns its manifest row, or None if it is too small."""
    img = Image.open(io.BytesIO(raw))
    width, height = img.size
    if min(width, height) < CROP:
        print(f"skipped {row.id}: {width}x{height} is under {CROP}")
        return None
    if row.split == "train":
        rng = random.Random(f"{seed}-{row.id}")
        x = rng.randint(0, width - CROP)
        y = rng.randint(0, height - CROP)
    else:
        x = (width - CROP) // 2
        y = (height - CROP) // 2
    path = Path("images") / f"{row.id}.jpg"
    img.crop((x, y, x + CROP, y + CROP)).convert("RGB").save(out / path, quality=95)
    return {
        "id": row.id,
        "dataset": "commfor_small",
        "split": row.split,
        "label": row.label,
        "generator": row.model_name,
        "architecture": row.architecture,
        "orig_format": img.format,
        "width": width,
        "height": height,
        "bytes": len(raw),
        "jpeg_quality": estimate_jpeg_quality(img) if img.format == "JPEG" else None,
        "has_exif": len(img.getexif()) > 0,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "crop_x": x,
        "crop_y": y,
        "path": str(path),
    }


def process_file(file_no, wanted, out, seed):
    """Download one parquet file, preprocess its wanted rows, and save their manifest rows."""
    part_path = out / "parts" / f"{file_no:03d}.parquet"
    # A file is done when its part holds every wanted row. The part may hold more, from a run
    # that built a larger subset; each manifest keeps only its own subset's rows.
    if part_path.exists() and set(wanted["id"]) <= set(pd.read_parquet(part_path)["src_id"]):
        return f"file {file_no}: already done"

    by_row = {row.row: row for row in wanted.itertuples()}
    records = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        local = hf_hub_download(
            REPO, file_name(file_no), repo_type="dataset", revision=REVISION, local_dir=tmp
        )
        row_no = 0
        for batch in pq.ParquetFile(local).iter_batches(batch_size=64, columns=["image_data"]):
            for value in batch.column("image_data"):
                if row_no in by_row:
                    row = by_row[row_no]
                    record = preprocess(value.as_py(), row, out, seed)
                    # `src_id` is kept for skipped images too, so a rerun knows the file is done.
                    records.append({"src_id": row.id, **(record or {})})
                row_no += 1
    pd.DataFrame(records).to_parquet(part_path, index=False)
    return f"file {file_no}: {len(records)} images"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, nargs="+", default=[1000], help="subset sizes, half real and half fake")
    p.add_argument("--out", default="data/commfor_small")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(exist_ok=True)
    disable_progress_bars()

    index_path = out / "index.parquet"
    if not index_path.exists():
        build_index().to_parquet(index_path, index=False)
    index = pd.read_parquet(index_path)

    subsets = {n: select(index, n, args.seed) for n in args.n}
    wanted = pd.concat(subsets.values()).drop_duplicates("id")
    by_file = list(wanted.groupby("file"))
    print(f"{len(wanted)} images in {len(by_file)} files")

    # Two files at a time: one downloads while the other is being cropped.
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(process_file, file_no, rows, out, args.seed) for file_no, rows in by_file]
        for done, job in enumerate(jobs, start=1):
            print(f"[{done}/{len(jobs)}] {job.result()}", flush=True)

    parts = pd.concat(pd.read_parquet(out / "parts" / f"{f:03d}.parquet") for f, _ in by_file)
    parts = parts.dropna(subset="id").drop(columns="src_id")
    for n, subset in subsets.items():
        manifest = parts[parts["id"].isin(subset["id"])].sort_values("id").reset_index(drop=True)
        manifest = manifest.astype({"label": int, "width": int, "height": int, "crop_x": int, "crop_y": int})
        manifest.to_parquet(out / f"manifest_{n}.parquet", index=False)
        print(f"manifest_{n}.parquet: {len(manifest)} images, {(manifest['split'] == 'practice').sum()} practice")


if __name__ == "__main__":
    main()
