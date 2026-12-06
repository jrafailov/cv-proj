"""Harness check: score the authors' released detector with our evaluation code.

    uv run python scripts/harness_check.py [--manifest data/commfor_eval/manifest.parquet]

The released model `OwensLab/commfor-model-224` is run through `aigi.evaluate.score`,
the same function that scores our own runs, on the CommunityForensics-Eval
manifest. If our test set, labels and scoring are right, its numbers land near
the paper's. Prints AUROC per condition and the paper's two metrics, and writes
`scores.parquet` and `results.parquet` into --results-dir.

The paper's numbers (Park and Owens, Table 2, row "Ours", on this test set):
mean average precision 0.971 and accuracy 0.861. Both are computed per
generator, on that generator's fakes and the reals paired with them, then
averaged over the generators. Accuracy calls an image fake when sigmoid(score)
is above 0.5.

One known difference. The authors resize the whole image so its short side is
256 and then take the center 224. Our harness takes the center 224 at native
resolution and never resizes. A gap to the paper's numbers measures that
difference as well as any mistake of ours.
"""

import argparse
from pathlib import Path

import pandas as pd
import timm
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from safetensors.torch import load_file
from sklearn.metrics import average_precision_score

from aigi.dataset import load_manifest
from aigi.evaluate import append, score
from aigi.metrics import auroc, bootstrap_auroc
from aigi.train import pick_device

REPO = "OwensLab/commfor-model-224"
REVISION = "26afc31e6b40c312c3fd42c05a758be62446215b"
RUN_ID = "commfor-model-224"
PAPER = {"mAP": 0.971, "accuracy": 0.861}
# The authors normalize with the ImageNet statistics (their dataloader.py, get_transform).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_released_model(device):
    """The authors' ViT-S/16 with one output logit, as in their models.py (ViTClassifier)."""
    model = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=1)
    weights = load_file(hf_hub_download(REPO, "model.safetensors", revision=REVISION))
    # Their class keeps the timm model in an attribute named `vit`.
    model.load_state_dict({name.removeprefix("vit."): w for name, w in weights.items()})
    # `aigi.evaluate.score` reads the normalization from here.
    model.pretrained_cfg = {"mean": IMAGENET_MEAN, "std": IMAGENET_STD}
    return model.to(device).eval()


def per_generator(scored):
    """Average precision and accuracy for each generator's fakes and paired reals."""
    rows = []
    for generator, group in scored.groupby("generator"):
        labels = group["label"].to_numpy()
        scores = group["score"].to_numpy()
        rows.append(
            {
                "generator": generator,
                "n": len(group),
                "average_precision": average_precision_score(labels, scores),
                "accuracy": ((scores > 0) == labels).mean(),  # sigmoid(score) > 0.5
                "auroc": auroc(labels, scores),
            }
        )
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="data/commfor_eval/manifest.parquet")
    p.add_argument("--conditions", nargs="+", default=["clean", "jpeg50", "downscale", "social"])
    p.add_argument("--results-dir", default="results_harness")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = pick_device("auto")
    model = load_released_model(device)
    df = load_manifest(args.manifest, split="test")
    labels = df["label"].to_numpy()
    cfg = OmegaConf.create(
        {"seed": args.seed, "batch_size": args.batch_size, "num_workers": args.num_workers}
    )

    score_rows, result_rows = [], []
    for condition in args.conditions:
        ids, scores = score(model, df, condition, cfg, device)
        assert ids == df["id"].tolist()  # the loader does not shuffle
        scored = df[["id", "label", "generator"]].assign(score=scores)
        table = per_generator(scored)
        low, high = bootstrap_auroc(labels, scores, seed=args.seed)
        result = {
            "run_id": RUN_ID,
            "test_set": "commfor_eval",
            "condition": condition,
            "n_real": int((labels == 0).sum()),
            "n_fake": int(labels.sum()),
            "auroc": auroc(labels, scores),
            "auroc_lo": low,
            "auroc_hi": high,
            "mAP": table["average_precision"].mean(),
            "accuracy": table["accuracy"].mean(),
        }
        result_rows.append(result)
        score_rows.append(
            scored.drop(columns="generator").assign(
                run_id=RUN_ID, test_set="commfor_eval", condition=condition
            )
        )
        print(
            f"{condition:<10} AUROC {result['auroc']:.3f} [{low:.3f}, {high:.3f}]"
            f"   mAP {result['mAP']:.3f}   accuracy {result['accuracy']:.3f}"
        )
        if condition == "clean":
            print(f"{'paper':<10} {'':<29}mAP {PAPER['mAP']:.3f}   accuracy {PAPER['accuracy']:.3f}")
            print(table.sort_values("average_precision").round(3).to_string(index=False))

    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    key = ["run_id", "test_set", "condition"]
    append(out / "scores.parquet", pd.concat(score_rows, ignore_index=True), key)
    append(out / "results.parquet", pd.DataFrame(result_rows), key)


if __name__ == "__main__":
    main()
