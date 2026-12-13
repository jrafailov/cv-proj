"""Shrink-factor intervention, added pair: a whole-number factor against a fractional one.

    uv run python scripts/shrink_factor_fractional.py build
    uv run python scripts/shrink_factor_fractional.py table

Why. Every fake in the 50K training set has a short side of 256, 512 or 1024, so
it is shrunk by a whole number, and about half the reals are not (found by
Pranaav's reproduction of V3, pull request 18). The four factors of
scripts/shrink_factor_variants.py are all whole numbers, so that test cannot say
whether the models react to a whole-number factor as such.

`build` cuts the same 2,000 large Eval originals at two more factors, 2.37 and 3,
the same way: a center square of side 256 x factor at native resolution (607 and
768 pixels), then the shared JPEG pass and the resize to 256. Factor 2 exists
already. Output: data/v2_shrink_fractional/k<factor>/commfor_eval/.

`table` reads the scores of every run at factors 2, 2.37 and 3 and reports, per
run and class, the share called fake at each and how far the 2.37 value lies
from the straight line between 2 and 3 (on a log scale of the factor). If the
models read "whole number" as a cue, 2.37 falls off that line.
Output: outputs/shrink-factor-fractional/.
"""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from rebuild_from_originals import DATASETS, resize_and_crop, with_shared_history

DATASET = "commfor_eval"
CROP = 256
SIDES = {"2.37": 607, "3": 768}  # factor: side of the native square
CHOSEN = "data/v2_shrink/k2/commfor_eval/manifest_clean.parquet"
OUT = Path("data/v2_shrink_fractional").resolve()
# ladder name: (results folder with thresholds, scores at factor 2, scores at the new factors)
LADDERS = {
    "50K": ("experiment_results/results_v2", "experiment_results/results_v2_shrink/k2", "experiment_results/results_shrink_fractional"),
    "500K": ("experiment_results/results_v2_pilot", "experiment_results/results_v2_shrink/k2", "experiment_results/results_shrink_fractional"),
    "Base 5e-5": ("experiment_results/results_v2_basefix", "experiment_results/results_v2_shrink/k2", "experiment_results/results_shrink_fractional"),
    "500K with Open Images": ("experiment_results/results_v2_oi", "experiment_results/results_openimages_500k_shrink/k2", "experiment_results/results_shrink_fractional"),
}


def process_file(job):
    file_path, column, wanted = job
    finished = OUT / "parts" / f"{file_path.stem}.done"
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
            for factor, side in SIDES.items():
                x, y = (width - side) // 2, (height - side) // 2
                crop, _, _ = resize_and_crop(img.crop((x, y, x + side, y + side)), image_id, "test", 0)
                crop.save(OUT / f"k{factor}" / DATASET / "images" / f"{image_id}.jpg", quality=95)
    finished.touch()


def build():
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    for factor in SIDES:
        (OUT / f"k{factor}" / DATASET / "images").mkdir(parents=True, exist_ok=True)
    chosen = pd.read_parquet(CHOSEN)
    _, file_pattern, column, _ = DATASETS[DATASET]
    numbers = chosen["id"].str.extract(r"-(\d+)-(\d+)$").astype(int)
    chosen = chosen.assign(file=numbers[0], row=numbers[1])
    jobs = [
        (Path("data/originals") / DATASET / file_pattern.format(file_no), column, dict(zip(rows["row"], rows["id"])))
        for file_no, rows in chosen.groupby("file")
    ]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for done, _ in enumerate(pool.map(process_file, jobs), start=1):
            if done % 40 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] files", flush=True)
    for factor in SIDES:
        folder = OUT / f"k{factor}" / DATASET
        manifest = chosen.drop(columns=["file", "row", "path", "shrink"], errors="ignore").assign(
            path=str(folder / "images") + "/" + chosen["id"] + ".jpg", shrink=float(factor)
        )
        missing = sum(not Path(path).exists() for path in manifest["path"])
        if missing:
            raise ValueError(f"factor {factor}: {missing} image files are missing")
        manifest.to_parquet(folder / "manifest_clean.parquet", index=False)
    print(f"{len(chosen)} images at factors {list(SIDES)} in {OUT}")


def table(out="outputs/shrink-factor-fractional"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    weight = math.log(2.37 / 2) / math.log(3 / 2)  # where 2.37 sits between 2 and 3 on a log scale
    rows = []
    for ladder, (results_dir, at_two, new) in LADDERS.items():
        results = pd.read_parquet(Path(results_dir) / "results.parquet").drop_duplicates("run_id").set_index("run_id")
        scores = {"2": pd.read_parquet(Path(at_two) / "scores.parquet")}
        for factor in SIDES:
            scores[factor] = pd.read_parquet(Path(new) / f"k{factor}" / "scores.parquet")
        for run_id, info in results.iterrows():
            share = {}
            for factor, table_ in scores.items():
                rows_ = table_[(table_["run_id"] == run_id) & (table_["condition"] == "clean")]
                if rows_.empty:
                    break
                share[factor] = (rows_["score"] > info["threshold"]).groupby(rows_["label"]).mean()
            if len(share) < 3:
                continue
            for label in (0, 1):
                two, frac, three = (100 * share[f][label] for f in ("2", "2.37", "3"))
                line = two + weight * (three - two)
                rows.append({"ladder": ladder, "model": info["model"], "seed": info["seed"], "run_id": run_id, "label": label,
                             "k2": two, "k2.37": frac, "k3": three, "on_the_line": line, "off_the_line": frac - line})  # fmt: skip
    table_ = pd.DataFrame(rows)
    table_.round(2).to_csv(out / "whole_against_fractional.csv", index=False)
    pd.set_option("display.width", 200)
    for label, name in [(0, "reals"), (1, "fakes")]:
        one = table_[table_["label"] == label]
        print(f"\nShare of {name} called fake, in points, mean over the runs of each ladder")
        print(one.groupby("ladder")[["k2", "k2.37", "k3", "on_the_line", "off_the_line"]].mean().round(1).to_string())
        print(f"runs: {len(one)}; off the line by 5 points or more: {(one['off_the_line'].abs() >= 5).sum()}; "
              f"largest: {one['off_the_line'].abs().max():.1f}; mean: {one['off_the_line'].mean():+.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["build", "table"])
    p.add_argument("--out", default="outputs/shrink-factor-fractional", help="folder the table step writes to")
    args = p.parse_args()
    build() if args.step == "build" else table(args.out)
