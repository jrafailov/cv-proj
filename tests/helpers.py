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


def opened(raw):
    return Image.open(io.BytesIO(raw))


def pixels(img):
    return np.asarray(img.convert("RGB"))
