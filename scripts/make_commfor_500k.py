"""Build the 500K training set: ten times the rebuilt 50K set, from the same original files.

    uv run python scripts/make_commfor_500k.py

Why. Ten passes over 47,500 images let the models memorise them. One pass over
475,000 images is the same number of training steps on ten times as many
different images:

    uv run python -m aigi.train configs/ladder_atto.yaml \
        manifest=data/v2_500k/manifest_clean.parquet epochs=1 warmup_epochs=0.1

Selection. The same rule as scripts/make_commfor_subset.py, with n = 500,000:
half real and half fake, split across the groups in proportion, each group
shuffled once with the seed and cut to length. A group's 50K rows are the start
of its 500K rows, so the 50K set is inside this one and its train and practice
rows keep their split. The script stops if that does not hold.

Preprocessing. Only train rows are built, with no damage, by the functions of
scripts/rebuild_from_originals.py: one compression history, short side resized
to 256, one 256x256 crop at a seeded position. The 47,498 train images already
in data/v2/commfor_small are used as they are.

Output. `data/v2_500k/images/<id>.jpg` and `data/v2_500k/manifest_clean.parquet`:
the 475,000 train rows, plus the 2,502 practice rows of data/v2/commfor_small so
that the practice split is the same one. The manifest has the columns of the
50K manifest, in the same order. The ones that describe the original file
(format, size, bytes, JPEG quality, EXIF, sha256) and the crop corner come from
the 50K manifest for its own rows and from the original files for the rest.

A rerun skips the original files it has finished. A folder built before the
manifest carried the original-file columns keeps its images: the originals are
read once more to describe them, and no image is decoded or written.

Needs `data/commfor_small/index.parquet` (written by make_commfor_subset.py),
the original files under `data/originals/commfor_small/`, and
`data/v2/commfor_small/` (written by rebuild_from_originals.py). Each has an
option, for a machine that keeps them elsewhere.
"""

import argparse
import io
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from aigi.build import ORIGINAL_FILE_COLUMNS, crop_corner, describe_original
from aigi.build import select_subset as select
from rebuild_from_originals import resize_and_crop, with_shared_history

ORIGINAL_FILE = "data/HFCF_small_{}.parquet"


def process_file(job):
    """Build the wanted train images of one original parquet file. Returns one row per image
    with the columns that describe its original and its crop corner."""
    file_no, file_path, wanted, out, seed = job
    part_path = out / "parts" / f"{file_no:03d}.parquet"
    if part_path.exists():
        return pd.read_parquet(part_path)
    # An earlier version of this script left a ".done" marker and no table. The images of
    # such a file are kept as they are, and its originals are read only to describe them.
    images_built = (out / "parts" / f"{file_no:03d}.done").exists()
    records = []
    # The file is mapped and read 16 rows at a time, which keeps a worker under 3 GB.
    parquet = pq.ParquetFile(file_path, memory_map=True, pre_buffer=False)
    row_no = 0
    for batch in parquet.iter_batches(batch_size=16, columns=["image_data"]):
        for value in batch.column("image_data"):
            image_id = wanted.get(row_no)
            row_no += 1
            if image_id is None:
                continue
            raw = value.as_py()
            described = describe_original(raw, Image.open(io.BytesIO(raw)))
            if images_built:
                x, y = crop_corner(described["width"], described["height"], image_id, "train", seed)
            else:
                crop, x, y = resize_and_crop(with_shared_history(raw), image_id, "train", seed)
                crop.save(out / "images" / f"{image_id}.jpg", quality=95)
            records.append({"id": image_id, **described, "crop_x": x, "crop_y": y})
    # Written under a temporary name first, so a part file that exists is always complete.
    unfinished = part_path.with_suffix(".tmp")
    pd.DataFrame(records).to_parquet(unfinished, index=False)
    unfinished.replace(part_path)
    return pd.DataFrame(records)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=500_000, help="subset size, half real and half fake")
    p.add_argument("--out", default="data/v2_500k")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6, help="original files processed at once")
    p.add_argument("--index", default="data/commfor_small/index.parquet", help="written by make_commfor_subset.py")
    p.add_argument("--small", default="data/v2/commfor_small", help="the rebuilt 50K set")
    p.add_argument("--originals", default="data/originals/commfor_small", help="folder of the original files")
    args = p.parse_args(argv)

    out, small_dir = Path(args.out), Path(args.small)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(exist_ok=True)
    chosen = select(pd.read_parquet(args.index), args.n, args.seed)
    small = pd.read_parquet(small_dir / "manifest_clean.parquet")
    both = small[["id", "split"]].merge(chosen[["id", "split"]], on="id", how="left", suffixes=("", "_big"))
    if not (both["split"] == both["split_big"]).all():
        raise ValueError("the 50K set is not inside this one with the same splits")

    train = chosen[chosen["split"] == "train"]
    already_built = train["id"].isin(small["id"])
    new = train[~already_built]
    print(f"{len(train)} train rows, {len(new)} to build", flush=True)
    jobs = [
        (file_no, Path(args.originals) / ORIGINAL_FILE.format(file_no), dict(zip(rows["row"], rows["id"])), out, args.seed)
        for file_no, rows in new.groupby("file")
    ]
    # The 50K rows are described in the 50K manifest. The parts describe the rest.
    described = [small[["id", *ORIGINAL_FILE_COLUMNS]]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, part in enumerate(pool.map(process_file, jobs), start=1):
            described.append(part)
            if done % 10 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] files", flush=True)
    # A part with no JPEG in it stores an empty `jpeg_quality`, so the types are set from the 50K manifest's.
    described = pd.concat(described, ignore_index=True).astype({c: small[c].dtype for c in ORIGINAL_FILE_COLUMNS})

    # Paths are relative to the manifest's folder, so the 50K images are reached through "..".
    to_small = os.path.relpath(small_dir, out)
    path = np.where(already_built, f"{to_small}/images/clean/" + train["id"] + ".jpg", "images/" + train["id"] + ".jpg")
    rows = pd.DataFrame(
        {"id": train["id"], "dataset": "commfor_small", "split": "train", "label": train["label"],
         "generator": train["model_name"], "architecture": train["architecture"], "path": path}
    )  # fmt: skip
    # A left merge keeps the rows in their order, which is the order training reads them in.
    rows = rows.merge(described, on="id", how="left", validate="one_to_one", indicator=True)
    if not (rows["_merge"] == "both").all():
        raise ValueError(f"{int((rows['_merge'] != 'both').sum())} train rows have no description of their original")
    rows = rows[list(small.columns)]
    practice = small[small["split"] == "practice"]
    practice = practice.assign(path=f"{to_small}/" + practice["path"])
    manifest = pd.concat([rows, practice], ignore_index=True)
    missing = sum(not (out / p).exists() for p in manifest["path"])
    if missing:
        raise ValueError(f"{missing} image files are missing")
    # Written under a temporary name first, so a manifest that exists is always complete.
    (out / "manifest.tmp").unlink(missing_ok=True)
    manifest.to_parquet(out / "manifest.tmp", index=False)
    (out / "manifest.tmp").replace(out / "manifest_clean.parquet")
    print(manifest.groupby(["split", "label"]).size().to_string())


if __name__ == "__main__":
    main()
