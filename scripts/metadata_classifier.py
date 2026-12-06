"""Metadata-only classifier: can real and fake be told apart without the pixels?

    uv run python scripts/metadata_classifier.py [--manifest data/commfor_small/manifest_50000.parquet]

Fits a gradient-boosted tree on file metadata alone, with no image content, and
scores it by AUROC on the practice split. It runs on two versions of the data:

    originals   the files as downloaded, described by the manifest columns
    crops       the preprocessed 256 crops that training reads, measured from the files

A high AUROC on the originals shows the raw data had a shortcut. Near 0.5 on
the crops means preprocessing removed it. Above 0.6 on the crops means a
shortcut survived. The one-feature rows show which column carries it.
"""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from aigi.dataset import load_manifest
from aigi.metrics import auroc, bootstrap_auroc

ORIGINAL_COLUMNS = ["orig_format", "width", "height", "bytes", "jpeg_quality", "has_exif"]


def crop_metadata(paths):
    """The same kind of metadata as the manifest holds for the originals, read from the crop files."""
    rows = []
    for path in paths:
        with Image.open(path) as img:  # reads the file header, not the pixels
            rows.append(
                {
                    "format": img.format,
                    "width": img.width,
                    "height": img.height,
                    "bytes": Path(path).stat().st_size,
                    # Files saved at one JPEG quality share one quantization table,
                    # so its sum stands in for the quality setting.
                    "quant_table_sum": sum(img.quantization[0]),
                    "has_exif": len(img.getexif()) > 0,
                }
            )
    return pd.DataFrame(rows)


def practice_auroc(features, labels, is_practice, seed):
    """Fit on the train rows. Return AUROC and its 95% interval on the practice rows."""
    model = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=seed)
    model.fit(features[~is_practice], labels[~is_practice])
    scores = model.predict_proba(features[is_practice])[:, 1]
    low, high = bootstrap_auroc(labels[is_practice], scores)
    return auroc(labels[is_practice], scores), low, high


def report(version, features, labels, is_practice, seed):
    """Print one row for all features together, then one row per feature alone."""
    feature_sets = {"all features": list(features.columns)}
    feature_sets.update({column: [column] for column in features.columns})
    for name, columns in feature_sets.items():
        value, low, high = practice_auroc(features[columns], labels, is_practice, seed)
        print(f"{version:<10} {name:<16} {value:.3f}  [{low:.3f}, {high:.3f}]")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="data/commfor_small/manifest_50000.parquet")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    manifest = load_manifest(args.manifest)
    labels = manifest["label"].to_numpy()
    is_practice = (manifest["split"] == "practice").to_numpy()

    originals = manifest[ORIGINAL_COLUMNS].copy()
    originals["orig_format"] = originals["orig_format"].astype("category")
    crops = crop_metadata(manifest["path"])
    crops["format"] = crops["format"].astype("category")

    print(f"{is_practice.sum()} practice rows, {(~is_practice).sum()} train rows")
    print(f"{'version':<10} {'features':<16} AUROC  95% interval")
    report("originals", originals, labels, is_practice, args.seed)
    report("crops", crops, labels, is_practice, args.seed)


if __name__ == "__main__":
    main()
