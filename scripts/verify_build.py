"""Tie each dataset on disk to the code that builds it.

    uv run python scripts/verify_build.py                          # every dataset found under data/
    uv run python scripts/verify_build.py --datasets v2_500k       # only this one

The datasets were built before their scripts were committed, so nothing on disk
says which code made them. This script closes that gap in two steps per dataset.

1. It rebuilds a random sample of the dataset's images (200 by default) from
   the original files, with the code of this checkout, and compares every
   rebuilt file with the stored one byte for byte. A test image of the rebuilt
   data is stored once per damage condition, and all of them are compared.
2. It writes `BUILD.json` beside the manifest: the script and arguments that
   build the dataset, the commit this check ran at, the row counts and sha256
   of each manifest, and what step 1 found.

It also checks, where the dataset's index is on disk, that the script's own
selection with those arguments gives exactly the rows of the manifest.

Run it from a clean checkout of `main`, so the commit in BUILD.json is one that
anyone can check out. The exit status is 0 when every compared file is
identical and 1 when any differs. A difference is listed in BUILD.json with the
largest pixel difference between the two decoded images, which separates a
different crop from an encoder that rounds differently.

The datasets, with the arguments the project built them with:

    commfor_small      make_commfor_subset.py --n 50000
    commfor_eval       make_commfor_eval.py
    openfake           make_openfake.py --per-generator 300
    v2/commfor_small   rebuild_from_originals.py commfor_small
    v2/commfor_eval    rebuild_from_originals.py commfor_eval
    v2/openfake        rebuild_from_originals.py openfake
    v2_500k            make_commfor_500k.py --n 500000

A dataset whose folder or original files are not on this machine is skipped
with a message; if every dataset is skipped the command fails. A manifest path
has to be relative to its dataset's folder: an image whose path is absolute is
reported as not rebuilt, and its stored file is left alone. Needs the original files under `data/originals/`, in the layout
rebuild_from_originals.py reads.

Cost. A CommunityForensics-Small original file is one block of 1 to 4 GB, and
reaching a row means reading the file up to it. So the sample is drawn from 20
original files picked at random, not from all 186. `--max-files 0` lifts that
limit. The files read are counted in BUILD.json.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from collections import namedtuple
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
import pyarrow.parquet as pq
from PIL import Image

import make_commfor_eval
import make_commfor_subset
import make_openfake
import rebuild_from_originals
from aigi import degrade
from aigi.build import select_subset

REPO_ROOT = Path(__file__).resolve().parents[1]
# The arguments the project built its datasets with. Every script's default seed is 0.
SMALL_N = 50_000
BIG_N = 500_000
PER_GENERATOR = 300
SmallRow = namedtuple("SmallRow", "id split label model_name architecture")


# ---- rebuilding one image. Each returns the files it wrote under `tmp` and the manifest fields it can vouch for.


def rebuild_first_small(raw, row, tmp, seed):
    """The first version of the training set: one crop at native resolution."""
    (tmp / "images").mkdir(exist_ok=True)
    source = SmallRow(row.id, row.split, row.label, row.generator, row.architecture)
    record = make_commfor_subset.preprocess(raw, source, tmp, seed)
    if record is None:
        raise ValueError("the script leaves this image out as too small")
    return [record["path"]], record


def rebuild_first_test(raw, row, tmp, seed):
    """The first version of a test set: the center crop at native resolution."""
    (tmp / "images").mkdir(exist_ok=True)
    return [row.path], make_commfor_eval.crop_and_save(raw, tmp / row.path)


def rebuild_v2(raw, row, tmp, seed):
    """The rebuilt data: shared history, the condition's damage, resize, crop."""
    base = rebuild_from_originals.with_shared_history(raw)
    paths, fields = [], {"sha256": hashlib.sha256(raw).hexdigest()}
    for condition in rebuild_from_originals.conditions_for(row.split):
        damaged = degrade.apply(condition, base, seed=seed)
        crop, x, y = rebuild_from_originals.resize_and_crop(damaged, row.id, row.split, seed)
        path = f"images/{condition}/{row.id}.jpg"
        (tmp / path).parent.mkdir(parents=True, exist_ok=True)
        crop.save(tmp / path, quality=95)
        paths.append(path)
        if condition == "clean":  # the corner in the manifest
            fields.update(crop_x=x, crop_y=y)
    return paths, fields


def rebuild_500k(raw, row, tmp, seed):
    """A train image of the 500K set: shared history, resize, crop, no damage."""
    base = rebuild_from_originals.with_shared_history(raw)
    crop, x, y = rebuild_from_originals.resize_and_crop(base, row.id, "train", seed)
    (tmp / row.path).parent.mkdir(parents=True, exist_ok=True)
    crop.save(tmp / row.path, quality=95)
    return [row.path], {"sha256": hashlib.sha256(raw).hexdigest(), "crop_x": x, "crop_y": y}


# ---- does the script's selection give the manifest's rows? Each returns a sentence.


def same_rows(expected, manifest, what):
    """Compare two id -> split tables."""
    got = manifest.set_index("id")["split"]
    if set(expected.index) == set(got.index) and (expected[got.index] == got).all():
        return f"reproduced: {what} gives exactly the manifest's {len(got)} rows and their splits"
    extra, missing = len(set(got.index) - set(expected.index)), len(set(expected.index) - set(got.index))
    moved = int((expected.reindex(got.index) != got).sum()) - extra
    return f"DIFFERS: {what} leaves out {extra} manifest rows, has {missing} more, and gives {moved} another split"


def selection_first_small(data, manifest, seed):
    chosen = select_subset(pd.read_parquet(data / "commfor_small" / "index.parquet"), SMALL_N, seed)
    return same_rows(chosen.set_index("id")["split"], manifest, f"select_subset(index, {SMALL_N}, seed={seed})")


def selection_openfake(data, manifest, seed):
    chosen = make_openfake.select(pd.read_parquet(data / "openfake" / "index.parquet"), PER_GENERATOR, seed)
    skipped = pd.read_parquet(data / "openfake" / "skipped.parquet")["id"]
    kept = chosen[~chosen["id"].isin(skipped)]
    expected = pd.Series("test", index=kept["id"])
    return same_rows(expected, manifest, f"select(index, {PER_GENERATOR}, seed={seed}) minus skipped.parquet")


def selection_v2(first_manifest):
    def check(data, manifest, seed):
        first = pd.read_parquet(data / first_manifest)
        return same_rows(first.set_index("id")["split"], manifest, first_manifest)

    return check


def selection_500k(data, manifest, seed):
    chosen = select_subset(pd.read_parquet(data / "commfor_small" / "index.parquet"), BIG_N, seed)
    small = pd.read_parquet(data / "v2" / "commfor_small" / "manifest_clean.parquet")
    expected = [*chosen.loc[chosen["split"] == "train", "id"], *small.loc[small["split"] == "practice", "id"]]
    if manifest["id"].tolist() == expected:
        return (
            f"reproduced: select_subset(index, {BIG_N}, seed={seed}) gives the manifest's {len(expected)} rows "
            "in the manifest's order, with the practice rows of v2/commfor_small"
        )
    return f"DIFFERS: select_subset(index, {BIG_N}, seed={seed}) does not give the manifest's rows in its order"


def specs():
    """Every dataset: where it is, what builds it, and how one of its images is rebuilt."""
    originals = {name: spec[1:3] for name, spec in rebuild_from_originals.DATASETS.items()}  # file pattern, column
    conditions = [f"manifest_{condition}.parquet" for condition in rebuild_from_originals.CONDITIONS]
    first = {name: Path(spec[0]).name for name, spec in rebuild_from_originals.DATASETS.items()}  # first-version manifests
    table = {
        "commfor_small": {
            "manifests": [first["commfor_small"]], "originals": "commfor_small",
            "script": "scripts/make_commfor_subset.py", "arguments": f"--n {SMALL_N}",
            "rebuild": rebuild_first_small, "selection": selection_first_small,
        },
        "commfor_eval": {
            "manifests": [first["commfor_eval"]], "originals": "commfor_eval",
            "script": "scripts/make_commfor_eval.py", "arguments": "",
            "rebuild": rebuild_first_test, "selection": None,  # the whole dataset is used
        },
        "openfake": {
            "manifests": [first["openfake"]], "originals": "openfake",
            "script": "scripts/make_openfake.py", "arguments": f"--per-generator {PER_GENERATOR}",
            "rebuild": rebuild_first_test, "selection": selection_openfake,
        },
        "v2_500k": {
            "manifests": ["manifest_clean.parquet"], "originals": "commfor_small",
            "script": "scripts/make_commfor_500k.py", "arguments": f"--n {BIG_N}",
            "rebuild": rebuild_500k, "selection": selection_500k,
            # The 50K images sit in v2/commfor_small and are checked there.
            "rows": lambda manifest: manifest[manifest["path"].str.startswith("images/")],
        },
    }  # fmt: skip
    for name in originals:
        table[f"v2/{name}"] = {
            "manifests": conditions, "originals": name,
            "script": "scripts/rebuild_from_originals.py", "arguments": name,
            "rebuild": rebuild_v2, "selection": selection_v2(f"{name}/{first[name]}"),
        }  # fmt: skip
    for spec in table.values():
        spec["pattern"], spec["column"] = originals[spec["originals"]]
    return table


# ---- reading originals and comparing files


def read_originals(file_path, column, wanted_rows):
    """Yield (row number, file bytes) for the wanted rows of one original parquet file.

    Only the row groups that hold a wanted row are read, 16 rows at a time, and a
    group is left as soon as its last wanted row is out. That keeps memory low on
    the files that are one 4 GB block.
    """
    parquet = pq.ParquetFile(file_path, memory_map=True, pre_buffer=False)
    wanted = set(wanted_rows)
    group_start = 0
    for group in range(parquet.num_row_groups):
        n_rows = parquet.metadata.row_group(group).num_rows
        in_group = {row for row in wanted if group_start <= row < group_start + n_rows}
        row_no, group_start = group_start, group_start + n_rows
        if not in_group:
            continue
        for batch in parquet.iter_batches(batch_size=16, row_groups=[group], columns=[column]):
            for value in batch.column(column):
                if row_no in in_group:
                    # OpenFake stores an image as a struct with its bytes inside.
                    yield row_no, value["bytes"].as_py() if column == "image" else value.as_py()
                row_no += 1
            if row_no > max(in_group):
                break


def compare_files(stored, rebuilt):
    """None when the two files hold the same bytes. Otherwise one sentence on how they differ."""
    if not stored.exists():
        return "the stored file is missing"
    if stored.read_bytes() == rebuilt.read_bytes():
        return None
    try:
        a = np.asarray(Image.open(stored).convert("RGB"), dtype=int)
    except OSError as error:
        return f"the stored file does not decode: {error}"
    b = np.asarray(Image.open(rebuilt).convert("RGB"), dtype=int)
    if a.shape != b.shape:
        return f"sizes differ: stored {a.shape[1]}x{a.shape[0]}, rebuilt {b.shape[1]}x{b.shape[0]}"
    gap = np.abs(a - b)
    if gap.max() == 0:
        return "bytes differ but the decoded pixels are identical"
    return f"pixels differ by at most {int(gap.max())} of 255, in {100 * (gap > 0).mean():.1f}% of the values"


def compare_fields(fields, row):
    """The manifest fields the rebuild gives another value for."""
    wrong = []
    for name, value in fields.items():
        if not hasattr(row, name):
            continue  # the 500K manifest of an older build has no original-file columns
        stored = getattr(row, name)
        both_empty = (value is None or value != value) and (stored is None or stored != stored)
        if not both_empty and value != stored:
            wrong.append(f"{name} is {stored!r} in the manifest and {value!r} rebuilt")
    return wrong


def draw_sample(rows, n, seed, max_files):
    """`n` random rows, with the original file and row each came from. An id ends in those two numbers."""
    numbers = rows["id"].str.extract(r"-(\d+)-(\d+)$").astype(int)
    rows = rows.assign(file=numbers[0], row=numbers[1])
    files = np.sort(rows["file"].unique())
    if max_files and len(files) > max_files:
        files = np.random.default_rng(seed).choice(files, max_files, replace=False)
        rows = rows[rows["file"].isin(files)]
    return rows.sample(n=min(n, len(rows)), random_state=seed), len(files)


def leaves_its_folder(path):
    """Whether a manifest path, joined to a folder, would name a file outside that folder."""
    path = Path(path)
    return path.is_absolute() or ".." in path.parts


def rebuild_sample(sample, spec, folder, originals, seed):
    """Rebuild every sampled image and compare it with what is stored.

    Returns how many files were compared, how many were identical, and every difference found.
    """
    compared, identical, differences = 0, 0, []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for file_no, rows in sample.groupby("file"):
            by_row = {row.row: row for row in rows.itertuples()}
            file_path = originals / spec["originals"] / spec["pattern"].format(file_no)
            found = 0
            for row_no, raw in read_originals(file_path, spec["column"], by_row):
                row = by_row[row_no]
                found += 1
                if leaves_its_folder(row.path):
                    # Joined to `tmp`, such a path is the stored file itself: the rebuild would
                    # overwrite it, compare it with itself and then remove it.
                    differences.append({"id": row.id, "file": row.path, "difference": "not rebuilt: the manifest path is not relative to the dataset's folder"})  # fmt: skip
                    continue
                try:
                    paths, fields = spec["rebuild"](raw, row, tmp, seed)
                except Exception as error:  # one bad original must not end the check
                    differences.append({"id": row.id, "file": row.path, "difference": f"not rebuilt: {error}"})
                    continue
                for path in paths:
                    if leaves_its_folder(path):  # never compare or remove a file outside `tmp`
                        differences.append({"id": row.id, "file": path, "difference": "not compared: the rebuilt path is not relative to the dataset's folder"})  # fmt: skip
                        continue
                    compared += 1
                    difference = compare_files(folder / path, tmp / path)
                    if difference:
                        differences.append({"id": row.id, "file": path, "difference": difference})
                    identical += difference is None
                    (tmp / path).unlink()
                for wrong in compare_fields(fields, row):
                    differences.append({"id": row.id, "file": "the manifest", "difference": wrong})
            if found < len(by_row):
                differences.append(
                    {"id": None, "file": str(file_path), "difference": f"{len(by_row) - found} sampled rows are not in it"}
                )
    return compared, identical, differences


# ---- BUILD.json


def manifest_summary(path):
    manifest = pd.read_parquet(path)
    counts = manifest.groupby(["split", "label"]).size()
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(manifest),
        "rows_by_split_and_label": {
            f"{split}, {'fake' if label else 'real'}": int(n) for (split, label), n in counts.items()
        },
    }


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)


def code_state():
    """The commit of this checkout, and whether it is what anyone else can check out."""
    return {
        "commit": git("rev-parse", "HEAD").stdout.strip(),
        "commit_is_on_origin_main": git("merge-base", "--is-ancestor", "HEAD", "origin/main").returncode == 0,
        # Untracked files count too: a script that was never committed is what this check exists to catch.
        "uncommitted_changes_in_scripts_or_src": bool(git("status", "--porcelain", "--", "scripts", "src").stdout.strip()),
        "python": platform.python_version(),
        "pillow": PIL.__version__,
        "platform": platform.platform(),
    }


def check_dataset(name, spec, data, originals, n, sample_seed, build_seed, max_files):
    """Check one dataset and write its BUILD.json. Returns the report, or None if the dataset is not here."""
    folder = data / name
    manifests = [folder / manifest for manifest in spec["manifests"]]
    absent = [str(path) for path in [*manifests, originals / spec["originals"]] if not path.exists()]
    if absent:
        print(f"{name}: skipped, {absent[0]} is not here")
        return None

    manifest = pd.read_parquet(manifests[0])
    sample, n_files = draw_sample(spec.get("rows", lambda rows: rows)(manifest), n, sample_seed, max_files)
    compared, identical, differences = rebuild_sample(sample, spec, folder, originals, build_seed)
    try:
        selection = spec["selection"](data, manifest, build_seed) if spec["selection"] else "not needed: every image of the dataset is used"
    except FileNotFoundError as error:
        selection = f"not checked: a file it needs is not here ({error.filename or error})"

    report = {
        "dataset": name,
        "built_by": {"script": spec["script"], "arguments": f"{spec['arguments']} --seed {build_seed}".strip()},
        "checked_with": {**code_state(), "date": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "manifests": {path.name: manifest_summary(path) for path in manifests},
        "selection": selection,
        "rebuild": {
            "sample_seed": sample_seed,
            "images_rebuilt": len(sample),
            "original_files_drawn_from": n_files,
            "files_compared": compared,
            "files_identical": identical,
            "differences": differences,
        },
    }
    (folder / "BUILD.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{name}: {len(sample)} images rebuilt, {identical} of {compared} files identical. Selection {selection.split(':')[0]}.")
    for d in differences[:10]:
        print(f"    {d['id']}  {d['file']}: {d['difference']}")
    if len(differences) > 10:
        print(f"    and {len(differences) - 10} more, all in {folder / 'BUILD.json'}")
    return report


def main(argv=None):
    table = specs()
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data", help="the folder that holds the datasets")
    p.add_argument("--originals", help="the folder that holds the original files. Default: <data>/originals")
    p.add_argument("--datasets", nargs="+", default=list(table), choices=list(table))
    p.add_argument("--n", type=int, default=200, help="images rebuilt per dataset")
    p.add_argument("--seed", type=int, default=0, help="draws the sample")
    p.add_argument("--build-seed", type=int, default=0, help="the --seed the datasets were built with")
    p.add_argument("--max-files", type=int, default=20, help="original files the sample is drawn from. 0 for all")
    args = p.parse_args(argv)

    data = Path(args.data)
    originals = Path(args.originals) if args.originals else data / "originals"
    reports = [
        check_dataset(name, table[name], data, originals, args.n, args.seed, args.build_seed, args.max_files)
        for name in args.datasets
    ]
    reports = [report for report in reports if report]
    if not reports:
        print(f"0 datasets checked: none of them is under {data}. Is --data the folder that holds the datasets?")
        return 1
    state = code_state()
    if not state["commit_is_on_origin_main"] or state["uncommitted_changes_in_scripts_or_src"]:
        print("Note: this checkout is not a clean commit of origin/main. BUILD.json says so. Rerun from main for the record.")
    failed = [r["dataset"] for r in reports if r["rebuild"]["differences"] or r["selection"].startswith("DIFFERS")]
    print(f"{len(reports)} datasets checked, {len(reports) - len(failed)} fully reproduced" + (f". Not reproduced: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
