"""Rebuild the 50K training set with the resize but without the shared JPEG pass (task V5).

    uv run python scripts/rebuild_mixed_history.py

Why. The rebuild of Dec 5 changed two things that affect clean scores: every
image got one JPEG quality 75 history, and images are resized to 256 before the
crop where the first version cropped at native resolution. Three of the four
combinations have trained models:

    native crop, mixed history     the first version      runs ladder-*
    native crop, shared history    the equalized set      runs q75eq-*
    resize, shared history         the rebuilt set        runs v2-*
    resize, mixed history          missing

This script builds the missing one: scripts/rebuild_from_originals.py with its
shared-history step replaced by a plain decode, clean condition only. The test
sets built the same way already exist as the `nopass` variants under
data/v2_checks/.

Output: data/resized_mixed_history/commfor_small/ with `images/clean/` and
`manifest_clean.parquet`, the same rows, ids, splits and crop positions as
data/v2/commfor_small/.
"""

import io
import sys

from PIL import Image

import rebuild_from_originals as rebuild


def decode_only(raw):
    """Decode an original and leave its compression history as it arrived."""
    return Image.open(io.BytesIO(raw)).convert("RGB")


def main():
    rebuild.with_shared_history = decode_only
    rebuild.CONDITIONS = ["clean"]
    rebuild.conditions_for = lambda split: ["clean"]
    sys.argv = [sys.argv[0], "commfor_small", "--out", "data/resized_mixed_history"]
    rebuild.main()


if __name__ == "__main__":
    main()
