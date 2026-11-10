"""Evaluation damage conditions.

Each condition is a pure function: PIL image in, PIL image out, same pixels
every time for the same input and seed, so every model sees identical damage.
Damage is applied before the center 224 crop, the way it happens on a platform.
"""

import io

from PIL import Image


def _jpeg(img: Image.Image, quality: int, subsampling: int = 2) -> Image.Image:
    # subsampling=2 is 4:2:0 chroma, what most platforms use
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out


def clean(img: Image.Image, seed: int = 0) -> Image.Image:
    return img.copy()


def jpeg50(img: Image.Image, seed: int = 0) -> Image.Image:
    return _jpeg(img, quality=50)


def downscale(img: Image.Image, seed: int = 0) -> Image.Image:
    """Down by 0.5x, then back to the original size."""
    w, h = img.size
    small = img.resize((max(1, w // 2), max(1, h // 2)), Image.Resampling.BICUBIC)
    return small.resize((w, h), Image.Resampling.BICUBIC)


def social(img: Image.Image, seed: int = 0) -> Image.Image:
    """Long side capped at 1080 px, then JPEG quality 80 with 4:2:0 chroma."""
    w, h = img.size
    scale = 1080 / max(w, h)
    if scale < 1:
        img = img.resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)
    return _jpeg(img, quality=80, subsampling=2)


CONDITIONS = {
    "clean": clean,
    "jpeg50": jpeg50,
    "downscale": downscale,
    "social": social,
}


def apply(condition: str, img: Image.Image, seed: int = 0) -> Image.Image:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}, expected one of {list(CONDITIONS)}")
    return CONDITIONS[condition](img, seed=seed)
