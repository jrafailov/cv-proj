"""Made-up images for the tests."""

import io

import numpy as np
from PIL import Image


def picture(seed, width=320, height=288):
    """A smooth random image. It compresses to a few KB, so a test can make many."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
    return Image.fromarray(coarse).resize((width, height), Image.Resampling.BICUBIC)


def encoded(img, fmt="PNG", **options):
    """The bytes of `img` saved in this format."""
    buffer = io.BytesIO()
    img.save(buffer, format=fmt, **options)
    return buffer.getvalue()


PER_FILE = 52  # images in each made-up original file of the training set


def original_bytes(i):
    """One made-up original. Formats and sizes vary, and the last two of each file are under 256 pixels."""
    rng = np.random.default_rng(i)
    width, height = (int(side) for side in rng.integers(256, 420, 2))
    if i % PER_FILE >= PER_FILE - 2:
        height = 200
    img = picture(i, width, height)
    if i % 3 == 0:
        return encoded(img, "PNG")
    return encoded(img, "JPEG", quality=75 if i % 3 == 1 else 90)


def small_index_row(file_no, row, raw):
    """The index row of one made-up training original, with the columns make_commfor_subset.py writes."""
    width, height = opened(raw).size
    label = row % 2
    # Reals are grouped by source and fakes by architecture.
    model_name = ("coco" if row % 5 else "ffhq") if label == 0 else f"generator-{row % 4}"
    architecture = "Real" if label == 0 else ("LatDiff" if row % 5 else "GAN")
    return {
        "label": label, "architecture": architecture, "model_name": model_name, "file": file_no, "row": row,
        "width": width, "height": height, "id": f"cfs-{file_no:03d}-{row:04d}",
        "group": model_name if label == 0 else architecture,
    }  # fmt: skip


def opened(raw):
    return Image.open(io.BytesIO(raw))


def pixels(img):
    return np.asarray(img.convert("RGB"))
