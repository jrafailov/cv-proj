"""Build the OpenFake test set: a sample of its test split as center crops plus a manifest.

    uv run python scripts/make_openfake.py [--per-generator 300] [--out data/openfake]

Writes `images/<id>.jpg`, `manifest.parquet` and `skipped.parquet` into --out.
Every row of the manifest has split "test".

Selection. The test split has 45,698 fakes from 20 generators and 45,699 reals
from two sources (imagenet, docci). The sample takes up to 300 fakes from each
generator; five generators have fewer and are taken whole. It takes as many
reals as fakes, split between the two sources in proportion to their share of
the split. Rows are drawn with the seed, so the same command rebuilds the same
sample. Images under 224 on a side are then left out, and all 189 of those are
ImageNet reals, so the manifest ends with 5,597 reals and 5,786 fakes.

Row ids. An image's id is `openfake-<file>-<row>`: the number of its parquet
file in `core/test` and its row in that file, at the pinned REVISION of the
dataset. `row_id` is the dataset's own id for the image.

Preprocessing. The same as scripts/make_commfor_eval.py: one center crop at
native resolution, 256 pixels on a side or the whole side where the image has
224 to 255 pixels there, saved as JPEG 95. Images under 224 on a side, and
images that fail to decode, are left out and listed in `skipped.parquet`.

Columns. The training manifest's columns plus `type`, `release_date` and
`row_id` from the dataset. `generator` is the dataset's `model`: the generator
for a fake, the source for a real. The dataset has no architecture labels, so
`architecture` is "Real" for reals and empty for fakes.

Cost. The test split is 13 parquet files, 68 GB. The chosen rows are spread
over all of them, so each file is downloaded whole, cropped, then deleted. A
rerun skips the files it has finished. With --originals the files are read
from a folder that already holds them and nothing is downloaded.

A second sample. --exclude takes the `manifest.parquet` and `skipped.parquet`
of an earlier sample and removes their ids from the index before the draw, so
the new sample shares no image with the earlier one:

    uv run python scripts/make_openfake.py --out data/openfake_confirmation \
        --seed 1 --exclude data/openfake/manifest.parquet data/openfake/skipped.parquet \
        --originals data/originals/openfake

The split holds some images more than once under different ids, so an id that
was not excluded can still be a file the earlier sample has. Where an excluded
file lists `sha256` (a manifest does), an image with the same checksum is left
out too and listed in `skipped.parquet` as "same file as an excluded image".

A generator that the earlier sample took whole has nothing left and is absent
from the new sample. The reals are split between the two sources in proportion
to what is left of each. `left_after_exclusion.csv` in --out lists, for each
generator and real source, the images in the split, the ones excluded, the ones
left and the ones drawn. Copy `index.parquet` from the earlier sample's folder
into --out first and the index is not built again.
"""

import argparse
import hashlib
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from huggingface_hub.utils import disable_progress_bars

from aigi.build import proportional_counts
from make_commfor_eval import crop_and_save

REPO = "ComplexDataLab/OpenFake"
REVISION = "d55c35d7425ae688a161c5026000352e0e91d331"
N_FILES = 13
INDEX_COLUMNS = ["label", "model", "type", "release_date", "row_id"]


def file_name(file_no):
    return f"core/test-{file_no:05d}-of-{N_FILES:05d}.parquet"


def build_index():
    """One row per image in the test split, from the small columns only (no image bytes)."""
    fs = HfFileSystem()
    tables = []
    for file_no in range(N_FILES):
        with fs.open(f"datasets/{REPO}@{REVISION}/{file_name(file_no)}") as f:
            df = pq.read_table(f, columns=INDEX_COLUMNS).to_pandas()
        df["file"] = file_no
        df["row"] = np.arange(len(df))
        tables.append(df)
        print(f"index: file {file_no + 1}/{N_FILES}", end="\r", flush=True)
    print()
    index = pd.concat(tables, ignore_index=True)
    index["id"] = [f"openfake-{f:02d}-{r:04d}" for f, r in zip(index["file"], index["row"])]
    return index


def select(index, per_generator, seed, exclude=()):
    """The rows of the sample: fakes per generator, then as many reals across the sources.

    Rows whose id is in `exclude` are removed before the draw.
    """
    index = index[~index["id"].isin(set(exclude))]
    index = index.sort_values("id")  # a fixed order, so the seed alone decides the draw
    fakes = index[index["label"] == "fake"]
    reals = index[index["label"] == "real"]
    chosen = []
    for _, rows in fakes.groupby("model"):
        chosen.append(rows.sample(n=min(per_generator, len(rows)), random_state=seed))
    n_fakes = sum(len(rows) for rows in chosen)
    for source, k in proportional_counts(reals["model"].value_counts(), n_fakes).items():
        chosen.append(reals[reals["model"] == source].sample(n=k, random_state=seed))
    return pd.concat(chosen, ignore_index=True)


def counts_left(index, exclude, chosen):
    """For each generator and real source: images in the split, excluded, left, and drawn."""
    groups = ["label", "model"]
    in_split = index.groupby(groups).size().rename("in_split")
    excluded = index[index["id"].isin(set(exclude))].groupby(groups).size().rename("excluded")
    drawn = chosen.groupby(groups).size().rename("drawn")
    table = pd.concat([in_split, excluded, drawn], axis=1).fillna(0).astype(int)
    table.insert(2, "left", table["in_split"] - table["excluded"])
    return table.reset_index()


SAME_FILE = "same file as an excluded image"


def preprocess(raw, row, out, excluded_files=frozenset()):
    """One image's row: its manifest fields, or a `skip_reason` if it was left out.

    `excluded_files` holds sha256 checksums. An image whose bytes have one of them is left out.
    """
    is_fake = row.label == "fake"
    record = {
        "id": row.id,
        "dataset": "openfake",
        "split": "test",
        "label": int(is_fake),
        "generator": row.model,
        "architecture": None if is_fake else "Real",
        "type": row.type,
        "release_date": row.release_date,
        "row_id": row.row_id,
        "skip_reason": None,
    }
    if excluded_files and hashlib.sha256(raw).hexdigest() in excluded_files:
        record["skip_reason"] = SAME_FILE
        return record
    path = Path("images") / f"{row.id}.jpg"
    try:
        record.update(crop_and_save(raw, out / path))
        record["path"] = str(path)
    except Exception as error:  # one bad image must not stop the run
        record["skip_reason"] = str(error)
    return record


def crop_wanted(local, by_row, out, excluded_files=frozenset()):
    """Preprocess the wanted rows of one parquet file on disk. Returns their records."""
    records = []
    # One row group (about 150 images) at a time. `iter_batches` over the whole file
    # keeps every row group it has read in memory, and a file is 5 GB.
    parquet = pq.ParquetFile(local)
    row_no = 0
    for group in range(parquet.num_row_groups):
        for image in parquet.read_row_group(group, columns=["image"]).column("image"):
            if row_no in by_row:
                records.append(preprocess(image["bytes"].as_py(), by_row[row_no], out, excluded_files))
            row_no += 1
    return records


def process_file(file_no, wanted, out, originals=None, excluded_files=frozenset()):
    """Preprocess the wanted rows of one parquet file and save the rows as a part file.

    The file is read from `originals` if that folder is given, and downloaded if not.
    """
    part_path = out / "parts" / f"{file_no:02d}.parquet"
    if part_path.exists() and set(pd.read_parquet(part_path)["id"]) == set(wanted["id"]):
        return f"file {file_no}: already done"

    by_row = {row.row: row for row in wanted.itertuples()}
    if originals:
        records = crop_wanted(Path(originals) / file_name(file_no), by_row, out, excluded_files)
    else:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            local = hf_hub_download(
                REPO, file_name(file_no), repo_type="dataset", revision=REVISION, local_dir=tmp
            )
            records = crop_wanted(local, by_row, out, excluded_files)
    # Written under a temporary name first, so a part file that exists is always complete.
    unfinished = part_path.with_suffix(".tmp")
    pd.DataFrame(records).to_parquet(unfinished, index=False)
    unfinished.replace(part_path)
    return f"file {file_no}: {len(records)} images"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-generator", type=int, default=300, help="fakes taken from each generator")
    p.add_argument("--out", default="data/openfake")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--files", type=int, nargs="+", help="only these file numbers, for a trial run")
    p.add_argument("--workers", type=int, default=3, help="files downloaded and cropped at once")
    p.add_argument("--exclude", nargs="+", default=[], metavar="PARQUET",
                   help="files with an id column (an earlier sample's manifest.parquet and skipped.parquet); "
                        "their ids are removed from the index before the draw, and an image with the "
                        "sha256 of one of their rows is left out")
    p.add_argument("--originals", help="a folder that already holds the split's parquet files, read in place of a download")
    args = p.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(exist_ok=True)
    disable_progress_bars()

    index_path = out / "index.parquet"
    if not index_path.exists():
        build_index().to_parquet(index_path, index=False)
    index = pd.read_parquet(index_path)
    exclude, excluded_files = set(), set()
    for path in args.exclude:
        exclude |= set(pd.read_parquet(path, columns=["id"])["id"])
        if "sha256" in pq.read_schema(path).names:
            excluded_files |= set(pd.read_parquet(path, columns=["sha256"])["sha256"])
    excluded_files = frozenset(excluded_files)
    wanted = select(index, args.per_generator, args.seed, exclude)
    if exclude:
        left = counts_left(index, exclude, wanted)
        left.to_csv(out / "left_after_exclusion.csv", index=False)
        print(f"{len(exclude)} ids excluded. {int((left['left'] == 0).sum())} generators or sources have nothing left")
    if args.files:
        wanted = wanted[wanted["file"].isin(args.files)]
    by_file = list(wanted.groupby("file"))
    print(f"{len(wanted)} images in {len(by_file)} files")

    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(process_file, file_no, rows, out, args.originals, excluded_files)
            for file_no, rows in by_file
        ]
        for done, job in enumerate(jobs, start=1):
            result = job.result()
            minutes = (time.time() - start) / 60
            print(f"[{done}/{len(jobs)}] {result}  ({minutes:.0f} min)", flush=True)

    rows = pd.concat(pd.read_parquet(out / "parts" / f"{f:02d}.parquet") for f, _ in by_file)
    is_skipped = rows["skip_reason"].notna()
    skipped = rows.loc[is_skipped, ["id", "label", "generator", "skip_reason"]]
    skipped.to_parquet(out / "skipped.parquet", index=False)

    manifest = rows[~is_skipped].drop(columns="skip_reason").sort_values("id").reset_index(drop=True)
    int_columns = ["label", "width", "height", "bytes", "crop_x", "crop_y"]
    manifest = manifest.astype({column: int for column in int_columns})
    manifest = manifest[[c for c in manifest.columns if c != "path"] + ["path"]]
    # Written under a temporary name first, so a manifest that exists is always complete.
    unfinished = out / "manifest.tmp"
    manifest.to_parquet(unfinished, index=False)
    unfinished.replace(out / "manifest.parquet")
    n_fake = int(manifest["label"].sum())
    print(f"manifest.parquet: {len(manifest) - n_fake} real, {n_fake} fake, {len(skipped)} skipped")
    if excluded_files:
        n_same = int((skipped["skip_reason"] == SAME_FILE).sum())
        print(f"{n_same} of the skipped are the same file as an excluded image")


if __name__ == "__main__":
    main()
