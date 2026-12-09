"""V1: a contact sheet of one image under each damage condition, in both orders.

    uv run python -m aigi.contact_sheet path/to/image.jpg --out results/contact_sheet.png

Platform order damages the original at full size, then resizes to 256 (what
the rebuilt test data stores). Input order resizes to 256 first, then
damages (what training does, and D1's recommended primary measure). Puts
both orders side by side, one column per condition, so you can see what each
order actually does to the same image.
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from aigi.degrade import CONDITIONS

CROP_SIZE = 256
CELL_PAD = 8
LABEL_HEIGHT = 20


def resize_to_crop(img: Image.Image, size: int = CROP_SIZE) -> Image.Image:
    """Shorter side to `size`, then center-crop - an illustration of the pipeline's resize step,
    not a pixel-exact match. The real pipeline (rebuild_from_originals.py's with_shared_history
    and resize_and_crop) uses bilinear and a shared JPEG-75 history first; this uses bicubic and
    skips that, so this contact sheet's platform row is close to a stored test crop but not the
    same pixels."""
    w, h = img.size
    scale = size / min(w, h)
    img = img.resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def platform_order(img: Image.Image, condition: str, seed: int = 0) -> Image.Image:
    damaged = CONDITIONS[condition](img, seed=seed)
    return resize_to_crop(damaged)


def input_order(img: Image.Image, condition: str, seed: int = 0) -> Image.Image:
    small = resize_to_crop(img)
    return CONDITIONS[condition](small, seed=seed)


def build_sheet(img: Image.Image, seed: int = 0) -> Image.Image:
    conditions = list(CONDITIONS)
    rows = [("platform", platform_order), ("input", input_order)]

    cell = CROP_SIZE + CELL_PAD
    width = cell * len(conditions) + CELL_PAD
    height = (cell + LABEL_HEIGHT) * len(rows) + CELL_PAD
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)

    for row_i, (row_name, order_fn) in enumerate(rows):
        y0 = row_i * (cell + LABEL_HEIGHT) + CELL_PAD
        for col_i, condition in enumerate(conditions):
            x0 = col_i * cell + CELL_PAD
            thumb = order_fn(img, condition, seed=seed)
            sheet.paste(thumb, (x0, y0 + LABEL_HEIGHT))
            draw.text((x0, y0), f"{row_name}/{condition}", fill="black")
    return sheet


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("image", help="path to one source image")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/contact_sheet.png")
    args = p.parse_args(argv)

    with Image.open(args.image) as img:
        sheet = build_sheet(img.convert("RGB"), seed=args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(out)
    return out


if __name__ == "__main__":
    main()
