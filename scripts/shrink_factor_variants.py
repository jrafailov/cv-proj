"""Build the shrink-factor intervention: the same large Eval originals at four shrink factors.

    uv run python scripts/shrink_factor_variants.py

Why. scripts/shrink_factor_saved_scores.py compares images that differ in source as
well as in shrink factor. Here each image is compared with itself. An original
whose short side is at least 2048 is cut to its center square of side 256 x k
at native resolution and then built like every clean test image, so it is
shrunk by exactly k. With k = 1, 2, 4 and 8 the same image reaches the model
at four shrink factors. If a model's calls ignore the amount of shrinking, the
share called fake is the same at all four.

Limit. A smaller k also shows a smaller part of the scene, and keeps more of
the shared JPEG pass, which is applied at native resolution before the cut.
The test changes all three together.

Selection. `--per-class` reals and as many fakes, drawn with the seed from the
clean Eval manifest rows whose original has a short side of at least 2048.

Output. `data/v2_shrink/k<k>/commfor_eval/images/<id>.jpg` and a
`manifest_clean.parquet` beside each, with absolute paths, which
scripts/score_v2.py reads with `--data data/v2_shrink/k<k>`. A rerun skips the
original files it has finished.

Needs `data/v2/commfor_eval/manifest_clean.parquet` and the original files
under `data/originals/commfor_eval/`.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from rebuild_from_originals import DATASETS, resize_and_crop, with_shared_history

DATASET = "commfor_eval"
CROP = 256
FACTORS = [1, 2, 4, 8]
LARGE = CROP * max(FACTORS)


def process_file(job):
    """Build the four variants of the wanted rows of one original parquet file."""
    file_path, column, wanted, out = job
    finished = out / "parts" / f"{file_path.stem}.done"
    if finished.exists():
        return
    parquet = pq.ParquetFile(file_path, memory_map=True, pre_buffer=False)
    row_no = 0
    for batch in parquet.iter_batches(batch_size=4, columns=[column]):
        for value in batch.column(column):
            image_id = wanted.get(row_no)
            row_no += 1
            if image_id is None:
                continue
            img = with_shared_history(value.as_py())
            width, height = img.size
            for k in FACTORS:
                side = CROP * k
                x, y = (width - side) // 2, (height - side) // 2
                crop, _, _ = resize_and_crop(img.crop((x, y, x + side, y + side)), image_id, "test", 0)
                crop.save(out / f"k{k}" / DATASET / "images" / f"{image_id}.jpg", quality=95)
    finished.touch()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="data/v2/commfor_eval/manifest_clean.parquet")
    p.add_argument("--out", default="data/v2_shrink")
    p.add_argument("--per-class", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4, help="original files processed at once")
    args = p.parse_args()

    out = Path(args.out).resolve()
    (out / "parts").mkdir(parents=True, exist_ok=True)
    for k in FACTORS:
        (out / f"k{k}" / DATASET / "images").mkdir(parents=True, exist_ok=True)

    clean = pd.read_parquet(args.manifest)
    large = clean[clean[["width", "height"]].min(axis=1) >= LARGE]
    chosen = pd.concat(
        [large[large["label"] == label].sample(n=args.per_class, random_state=args.seed) for label in (0, 1)]
    ).sort_values("id")
    print("reals by source:", chosen.loc[chosen["label"] == 0, "real_source"].value_counts().to_dict())
    print("fakes by generator:", chosen.loc[chosen["label"] == 1, "generator"].value_counts().to_dict(), flush=True)

    _, file_pattern, column, _ = DATASETS[DATASET]
    numbers = chosen["id"].str.extract(r"-(\d+)-(\d+)$").astype(int)
    chosen = chosen.assign(file=numbers[0], row=numbers[1])
    jobs = [
        (Path("data/originals") / DATASET / file_pattern.format(file_no), column, dict(zip(rows["row"], rows["id"])), out)
        for file_no, rows in chosen.groupby("file")
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, _ in enumerate(pool.map(process_file, jobs), start=1):
            if done % 20 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] files", flush=True)

    for k in FACTORS:
        folder = out / f"k{k}" / DATASET
        manifest = chosen.drop(columns=["file", "row", "crop_x", "crop_y"]).assign(
            path=str(folder / "images") + "/" + chosen["id"] + ".jpg", shrink=k
        )
        missing = sum(not Path(path).exists() for path in manifest["path"])
        if missing:
            raise ValueError(f"k={k}: {missing} image files are missing")
        manifest.to_parquet(folder / "manifest_clean.parquet", index=False)
    print(f"{len(chosen)} images at shrink factors {FACTORS} in {out}")


if __name__ == "__main__":
    main()
