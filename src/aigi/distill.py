"""Distillation: a student trained against the label and a teacher's saved logit.

The roadmap's recipe (docs/project-roadmap.md, "Distillation"):

1. Every stored 256 crop has five fixed 224 crops, the four corners and the center.
2. scripts/teacher_logits.py saves the teacher's logit on each clean crop.
3. In student training one of the five crops is sampled, the image is damaged with
   the ladder's probability, and the student is trained against both the label and
   the teacher's logit for that clean crop.

This module holds the three pieces `aigi.train` needs for that: the positions of
the five crops, a dataset that samples one of them and hands back the teacher's
logit for it, and the loss.
"""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

CROPS = ["top_left", "top_right", "bottom_left", "bottom_right", "center"]  # torchvision FiveCrop's order
CROP_SIZE = 224


def crop_box(name, width, height, size=CROP_SIZE):
    """The (left, top, right, bottom) box of one of the five crops, where torchvision's FiveCrop cuts it."""
    left = {"top_left": 0, "bottom_left": 0, "top_right": width - size, "bottom_right": width - size,
            "center": int(round((width - size) / 2.0))}[name]  # fmt: skip
    top = {"top_left": 0, "top_right": 0, "bottom_left": height - size, "bottom_right": height - size,
           "center": int(round((height - size) / 2.0))}[name]  # fmt: skip
    return left, top, left + size, top + size


def load_teacher_logits(path, ids):
    """The teacher's five logits for these image ids, as a float tensor of shape (len(ids), 5) in CROPS order."""
    table = pd.read_parquet(Path(path)).set_index("id")
    missing = [image_id for image_id in ids if image_id not in table.index]
    if missing:
        raise ValueError(f"{path} has no logits for {len(missing)} training images, the first is {missing[0]}")
    return torch.tensor(table.loc[list(ids), CROPS].to_numpy(), dtype=torch.float32)


class FiveCropDataset(Dataset):
    """Yields (image tensor, label, id, teacher logit) for one sampled crop of each image.

    `damage` takes and returns a PIL image and is applied to the stored 256 image
    before the crop is cut, the order the ladder trains in. The teacher's logit is
    the one saved for the same crop of the clean image. `to_tensor` turns the 224
    crop into the model's input. There is no flip, because the teacher's logits
    were saved for unflipped crops.
    """

    def __init__(self, df, teacher_logits, damage, to_tensor):
        if len(df) != len(teacher_logits):
            raise ValueError("one row of teacher logits is needed per image")
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.ids = df["id"].astype(str).tolist()
        self.teacher_logits = teacher_logits
        self.damage = damage
        self.to_tensor = to_tensor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        which = torch.randint(len(CROPS), (1,)).item()
        with Image.open(self.paths[i]) as img:
            img = self.damage(img.convert("RGB"))
            if min(img.size) < CROP_SIZE:  # PIL would pad the crop with black instead of failing
                raise ValueError(f"{self.paths[i]} is {img.width}x{img.height}, too small for a {CROP_SIZE} crop")
            crop = img.crop(crop_box(CROPS[which], *img.size))
        return self.to_tensor(crop), self.labels[i], self.ids[i], self.teacher_logits[i, which]


def distill_loss(student_logits, teacher_logits, labels, alpha, temperature):
    """The roadmap's distillation loss, as one number for the batch (the mean over its images).

    student_logits   float tensor of shape (batch,), the student's raw logits
    teacher_logits   float tensor of shape (batch,), the teacher's raw logits for the same crops
    labels           float tensor of shape (batch,), 1 for fake and 0 for real
    alpha            weight of the teacher's part; the label's part gets 1 - alpha
    temperature      the T of the roadmap's formula

    The formula is in docs/project-roadmap.md under "Distillation".
    """
    loss_fn = torch.nn.BCEWithLogitsLoss()
    student_part = loss_fn(student_logits.float(), labels)
    soft_target = torch.sigmoid(teacher_logits / temperature)
    teacher_part = loss_fn(student_logits / temperature, soft_target)
    loss = (1 - alpha) * student_part + alpha * teacher_part * temperature ** 2
    return loss
