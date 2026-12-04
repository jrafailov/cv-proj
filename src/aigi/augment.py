"""Training damage.

With some probability an image gets one of blur, downscale or JPEG at a random
strength. The evaluation conditions in degrade.py are fixed so every model sees
the same pixels. These are random on purpose.
"""

import torch
from PIL import Image, ImageFilter

from aigi.degrade import _jpeg


def uniform(low, high):
    return low + (high - low) * torch.rand(1).item()


def blur(img: Image.Image) -> Image.Image:
    # PIL's radius is the Gaussian sigma
    return img.filter(ImageFilter.GaussianBlur(radius=uniform(0.1, 2.0)))


def downscale(img: Image.Image) -> Image.Image:
    """Down by a factor in 0.5 to 1, then back to the original size."""
    factor = uniform(0.5, 1.0)
    w, h = img.size
    small = img.resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.Resampling.BICUBIC)
    return small.resize((w, h), Image.Resampling.BICUBIC)


def jpeg(img: Image.Image) -> Image.Image:
    quality = torch.randint(50, 96, (1,)).item()
    return _jpeg(img, quality=quality)


DAMAGES = [blur, downscale, jpeg]


class RandomDamage:
    """A class and not a lambda so DataLoader workers can pickle it."""

    def __init__(self, prob: float = 0.5):
        self.prob = prob

    def __call__(self, img: Image.Image) -> Image.Image:
        if torch.rand(1).item() >= self.prob:
            return img
        pick = torch.randint(len(DAMAGES), (1,)).item()
        return DAMAGES[pick](img)
