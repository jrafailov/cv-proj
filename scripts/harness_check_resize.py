"""Harness check, part 2: does the authors' preprocessing explain the gap to the paper?

    uv run python scripts/harness_check_resize.py [--every 8]

Run scripts/harness_check.py first. It scores the released detector on our
crops, which are cut at native resolution. The authors instead resize the whole
image so its short side is 256, then take the center 224. That needs the
originals, which we do not keep, so this script downloads every Nth parquet file
of CommunityForensics-Eval again, scores each original under the authors'
preprocessing, and compares with the score the same image got from our harness.

Prints AUROC and the paper's two metrics for both preprocessings on the same
images, and writes `resize_check.parquet` (one row per image, both scores) into
--results-dir. With --every 8 it downloads 52 files, about 26 GB, and deletes
each one after reading it.

Two limits. Our crops were also saved as JPEG 95, so the difference between the
two rows is the resize and that re-save together. And a parquet file holds one
generator and one label, so the sample is not half real and half fake within
each generator, which moves the paper's two metrics by a few thousandths
against the whole test set.
"""

import argparse
import io
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import disable_progress_bars
from PIL import Image
from torchvision import transforms

from aigi.metrics import auroc
from aigi.train import pick_device
from harness_check import IMAGENET_MEAN, IMAGENET_STD, PAPER, load_released_model, per_generator
from make_commfor_eval import N_FILES, REPO, REVISION, file_name

# The authors' test transform for the 224 model (their dataloader.py, get_transform).
AUTHORS_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


def load_originals(file_no, wanted_ids, scratch):
    """Download one parquet file. Return the ids and preprocessed tensors of its wanted rows."""
    ids, tensors = [], []
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        local = hf_hub_download(
            REPO, file_name(file_no), repo_type="dataset", revision=REVISION, local_dir=tmp
        )
        # One row group at a time, so a file of 22 MB camera TIFFs is never held whole.
        parquet = pq.ParquetFile(local)
        row_no = 0
        for group in range(parquet.num_row_groups):
            for raw in parquet.read_row_group(group, columns=["image_data"]).column("image_data"):
                image_id = f"cfe-{file_no:03d}-{row_no:03d}"
                row_no += 1
                if image_id in wanted_ids:  # rows our test set skipped are left out here too
                    img = Image.open(io.BytesIO(raw.as_py())).convert("RGB")
                    ids.append(image_id)
                    tensors.append(AUTHORS_TRANSFORM(img))
    return ids, torch.stack(tensors) if tensors else torch.empty(0, 3, 224, 224)


def summarize(name, scored):
    table = per_generator(scored)
    labels, scores = scored["label"].to_numpy(), scored["score"].to_numpy()
    print(
        f"{name:<28} AUROC {auroc(labels, scores):.3f}"
        f"   mAP {table['average_precision'].mean():.3f}   accuracy {table['accuracy'].mean():.3f}"
    )
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--every", type=int, default=8, help="use every Nth parquet file")
    p.add_argument("--manifest", default="data/commfor_eval/manifest.parquet")
    p.add_argument("--results-dir", default="results_harness")
    p.add_argument("--workers", type=int, default=2, help="files downloaded and decoded at once")
    args = p.parse_args()

    out = Path(args.results_dir)
    disable_progress_bars()
    device = pick_device("auto")
    model = load_released_model(device)
    manifest = pd.read_parquet(args.manifest)[["id", "label", "generator"]]
    wanted_ids = set(manifest["id"])
    file_nos = range(0, N_FILES, args.every)

    ids, scores = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(load_originals, file_no, wanted_ids, out) for file_no in file_nos]
        for done, job in enumerate(jobs, start=1):
            file_ids, x = job.result()
            with torch.no_grad():
                for batch in x.split(64):
                    scores.extend(model(batch.to(device)).squeeze(1).float().cpu().tolist())
            ids.extend(file_ids)
            print(f"[{done}/{len(jobs)}] {len(ids)} images", flush=True)

    ours = pd.read_parquet(out / "scores.parquet")
    ours = ours[ours["condition"] == "clean"][["id", "score"]].rename(columns={"score": "score_ours"})
    both = pd.DataFrame({"id": ids, "score_authors": scores}).merge(manifest, on="id").merge(ours, on="id")
    both.to_parquet(out / "resize_check.parquet", index=False)

    n_fake = int(both["label"].sum())
    print(f"\n{len(both) - n_fake} real, {n_fake} fake, the same images under both preprocessings")
    a = summarize("authors (resize to 256)", both.rename(columns={"score_authors": "score"}))
    b = summarize("ours (native-resolution crop)", both.rename(columns={"score_ours": "score"}))
    print(f"{'paper, whole test set':<28} {'':<11}   mAP {PAPER['mAP']:.3f}   accuracy {PAPER['accuracy']:.3f}")
    compare = a[["generator", "n", "average_precision"]].merge(
        b[["generator", "average_precision"]], on="generator", suffixes=("_authors", "_ours")
    )
    print(compare.sort_values("average_precision_ours").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
