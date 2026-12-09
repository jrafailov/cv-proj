"""Helpers the dataset build scripts share.

Each of these was written out in two or three of the scripts under scripts/
(make_commfor_subset.py, make_commfor_500k.py, make_commfor_eval.py and
make_openfake.py). They live here once so the copies cannot drift apart, and
so tests/test_build.py can cover them on a machine with no data.

Nothing here reads a file or touches the network.
"""

import hashlib
import io
import random

import numpy as np
import pandas as pd
from PIL import Image

from aigi import degrade

CROP = 256  # the side of a stored crop, and the shortest side a training original may have
SHARED_QUALITY = 75  # the JPEG quality every original is given one compression history at
PRACTICE_EVERY = 20  # every 20th row of a group's shuffled order goes to the practice split (5%)
# The manifest columns that describe an image's original file and where its crop was taken.
ORIGINAL_FILE_COLUMNS = ["orig_format", "width", "height", "bytes", "jpeg_quality", "has_exif", "sha256", "crop_x", "crop_y"]

# The luminance quantization table of the JPEG standard. An encoder at quality q
# scales this table, so a file's own table tells us q.
STANDARD_LUMINANCE = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]  # fmt: skip


def luminance_table_sum(quality):
    """The sum of the luminance table libjpeg writes at this quality setting."""
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality
    return sum(min(max((entry * scale + 50) // 100, 1), 255) for entry in STANDARD_LUMINANCE)


def estimate_jpeg_quality(img):
    """The quality setting whose luminance table is closest to this JPEG's."""
    table_sum = sum(img.quantization[0])
    return min(range(1, 101), key=lambda quality: abs(luminance_table_sum(quality) - table_sum))


def describe_original(raw, img, jpeg_formats=("JPEG",)):
    """The manifest columns that describe an original file, in the manifest's order.

    `raw` is the file's bytes and `img` the same file opened with Pillow. A
    `jpeg_quality` is estimated only for the formats in `jpeg_formats`. The
    training manifest was built with ("JPEG",) and the two test manifests with
    ("JPEG", "MPO"), and each build script keeps passing its own.
    """
    width, height = img.size
    return {
        "orig_format": img.format,
        "width": width,
        "height": height,
        "bytes": len(raw),
        "jpeg_quality": estimate_jpeg_quality(img) if img.format in jpeg_formats else None,
        "has_exif": len(img.getexif()) > 0,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def resized_size(width, height, side=CROP):
    """The size of a `width` x `height` image after its short side is resized to `side`."""
    scale = side / min(width, height)
    return max(side, round(width * scale)), max(side, round(height * scale))


def crop_corner(width, height, image_id, split, seed, side=CROP):
    """The corner of the `side` x `side` crop taken after the short side is resized to `side`.

    A train image gets a position drawn from its id and the seed, so a rebuild
    takes the same crop. Every other image gets the center.
    """
    new_width, new_height = resized_size(width, height, side)
    if split == "train":
        rng = random.Random(f"{seed}-{image_id}")
        return rng.randint(0, new_width - side), rng.randint(0, new_height - side)
    return (new_width - side) // 2, (new_height - side) // 2


def with_shared_history(raw):
    """Decode an original. Unless it is already a quality 75 JPEG, compress it once at that quality."""
    img = Image.open(io.BytesIO(raw))
    is_shared = img.format in ("JPEG", "MPO") and estimate_jpeg_quality(img) == SHARED_QUALITY
    img = img.convert("RGB")
    return img if is_shared else degrade._jpeg(img, quality=SHARED_QUALITY, subsampling=2)


def resize_and_crop(img, image_id, split, seed, side=CROP):
    """Short side to `side`, then one `side` x `side` crop. Returns the crop and its corner."""
    x, y = crop_corner(*img.size, image_id, split, seed, side)
    img = img.resize(resized_size(*img.size, side), Image.Resampling.BILINEAR)
    return img.crop((x, y, x + side, y + side)), x, y


def proportional_counts(group_sizes, total):
    """Split `total` across the groups in proportion to their sizes, summing exactly to `total`."""
    exact = group_sizes / group_sizes.sum() * total
    counts = np.floor(exact).astype(int)
    leftover = total - counts.sum()
    counts[(exact - counts).nlargest(leftover).index] += 1
    return counts


def select_subset(index, n, seed):
    """The rows of an n-image subset of CommunityForensics-Small, with their split.

    Half real and half fake. Each half is split across its groups in proportion
    to the full dataset. A group is shuffled once with the seed and cut to
    length, so a smaller subset is the start of a larger one and its rows keep
    their split. Images under CROP pixels on a side are left out.
    """
    eligible = index[index[["width", "height"]].min(axis=1) >= CROP]
    chosen = []
    for label in (0, 1):
        pool = eligible[eligible["label"] == label]
        counts = proportional_counts(pool["group"].value_counts(), n // 2)
        for group, k in counts.items():
            rows = pool[pool["group"] == group].sample(frac=1, random_state=seed).head(k)
            is_practice = np.arange(k) % PRACTICE_EVERY == PRACTICE_EVERY // 2
            chosen.append(rows.assign(split=np.where(is_practice, "practice", "train")))
    return pd.concat(chosen, ignore_index=True)
