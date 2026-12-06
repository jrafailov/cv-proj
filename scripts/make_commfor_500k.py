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
that the practice split is the same one. A rerun skips the original files it
has finished.

Needs `data/commfor_small/index.parquet` (written by make_commfor_subset.py),
the original files under `data/originals/commfor_small/`, and
`data/v2/commfor_small/` (written by rebuild_from_originals.py).
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from rebuild_from_originals import resize_and_crop, with_shared_history

CROP = 256
PRACTICE_EVERY = 20
SMALL = Path("data/v2/commfor_small")
ORIGINALS = "data/originals/commfor_small/data/HFCF_small_{}.parquet"


def proportional_counts(group_sizes, total):
    """Split `total` across the groups in proportion to their sizes, summing exactly to `total`."""
    exact = group_sizes / group_sizes.sum() * total
    counts = np.floor(exact).astype(int)
    counts[(exact - counts).nlargest(total - counts.sum()).index] += 1
    return counts


def select(index, n, seed):
    """The rows of an n-image subset, with their split. The rule of make_commfor_subset.py."""
    eligible = index[index[["width", "height"]].min(axis=1) >= CROP]
    chosen = []
    for label in (0, 1):
        pool = eligible[eligible["label"] == label]
        for group, k in proportional_counts(pool["group"].value_counts(), n // 2).items():
            rows = pool[pool["group"] == group].sample(frac=1, random_state=seed).head(k)
            is_practice = np.arange(k) % PRACTICE_EVERY == PRACTICE_EVERY // 2
            chosen.append(rows.assign(split=np.where(is_practice, "practice", "train")))
    return pd.concat(chosen, ignore_index=True)


def process_file(job):
    """Build the wanted train images of one original parquet file."""
    file_no, wanted, out, seed = job
    finished = out / "parts" / f"{file_no:03d}.done"
    if finished.exists():
        return
    # The file is mapped and read 16 rows at a time, which keeps a worker under 3 GB.
    parquet = pq.ParquetFile(ORIGINALS.format(file_no), memory_map=True, pre_buffer=False)
    row_no = 0
    for batch in parquet.iter_batches(batch_size=16, columns=["image_data"]):
        for value in batch.column("image_data"):
            image_id = wanted.get(row_no)
            row_no += 1
            if image_id is None:
                continue
            crop, _, _ = resize_and_crop(with_shared_history(value.as_py()), image_id, "train", seed)
            crop.save(out / "images" / f"{image_id}.jpg", quality=95)
    finished.touch()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=500_000, help="subset size, half real and half fake")
    p.add_argument("--out", default="data/v2_500k")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6, help="original files processed at once")
    args = p.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(exist_ok=True)
    chosen = select(pd.read_parquet("data/commfor_small/index.parquet"), args.n, args.seed)
    small = pd.read_parquet(SMALL / "manifest_clean.parquet")
    both = small[["id", "split"]].merge(chosen[["id", "split"]], on="id", how="left", suffixes=("", "_big"))
    if not (both["split"] == both["split_big"]).all():
        raise ValueError("the 50K set is not inside this one with the same splits")

    train = chosen[chosen["split"] == "train"]
    already_built = train["id"].isin(small["id"])
    new = train[~already_built]
    print(f"{len(train)} train rows, {len(new)} to build", flush=True)
    jobs = [(file_no, dict(zip(rows["row"], rows["id"])), out, args.seed) for file_no, rows in new.groupby("file")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, _ in enumerate(pool.map(process_file, jobs), start=1):
            if done % 10 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] files", flush=True)

    # Paths are relative to the manifest's folder, so the 50K images are reached through "..".
    to_small = os.path.relpath(SMALL, out)
    path = np.where(already_built, f"{to_small}/images/clean/" + train["id"] + ".jpg", "images/" + train["id"] + ".jpg")
    rows = pd.DataFrame(
        {"id": train["id"], "dataset": "commfor_small", "split": "train", "label": train["label"],
         "generator": train["model_name"], "architecture": train["architecture"], "path": path}
    )  # fmt: skip
    practice = small.loc[small["split"] == "practice", list(rows.columns)]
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
