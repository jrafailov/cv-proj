"""Read a manifest and serve its images.

The manifest is one parquet table per dataset, one row per image. This code
needs only `id`, `split`, `label` (1 = fake) and `path`. A relative `path` is
resolved against the manifest's own folder.
"""

from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

REQUIRED_COLUMNS = ["id", "split", "label", "path"]


def load_manifest(manifest_path, split=None) -> pd.DataFrame:
    manifest_path = Path(manifest_path)
    df = pd.read_parquet(manifest_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{manifest_path} is missing columns {missing}")
    if split is not None:
        df = df[df["split"] == split]
        if df.empty:
            raise ValueError(f"no rows with split == {split!r} in {manifest_path}")
    root = manifest_path.parent
    df = df.assign(path=[str(p if Path(p).is_absolute() else root / p) for p in df["path"]])
    return df.reset_index(drop=True)


class ManifestDataset(Dataset):
    """Yields (image tensor, label, id). `transform` takes a PIL image."""

    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.ids = df["id"].astype(str).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            x = self.transform(img.convert("RGB"))
        return x, self.labels[i], self.ids[i]
