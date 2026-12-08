import math

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image
from torchvision import transforms

from aigi import distill
from aigi import train as train_module
from aigi.train import DEFAULTS, train


@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))


def test_crop_boxes_are_where_five_crop_cuts(img):
    reference = transforms.FiveCrop(distill.CROP_SIZE)(img)
    for name, expected in zip(distill.CROPS, reference):
        ours = img.crop(distill.crop_box(name, *img.size))
        assert np.array_equal(np.asarray(ours), np.asarray(expected)), name


@pytest.fixture
def tiny_set(tmp_path, img):
    """Eight images on disk, their manifest rows, and a teacher logit that names the crop: 10 * image + crop."""
    rows = []
    for i in range(8):
        path = tmp_path / f"im{i}.png"
        img.rotate(45 * i).save(path)
        rows.append({"id": f"im{i}", "split": "train", "label": i % 2, "path": str(path)})
    df = pd.DataFrame(rows)
    logits = pd.DataFrame(
        [[10.0 * i + k for k in range(len(distill.CROPS))] for i in range(8)], columns=distill.CROPS
    )
    logits.insert(0, "id", df["id"])
    df.to_parquet(tmp_path / "manifest.parquet", index=False)
    logits.sample(frac=1, random_state=0).to_parquet(tmp_path / "teacher_logits.parquet", index=False)  # shuffled rows
    return tmp_path, df


def test_logits_are_lined_up_with_the_images(tiny_set):
    folder, df = tiny_set
    table = distill.load_teacher_logits(folder / "teacher_logits.parquet", df["id"])
    assert table.shape == (8, 5)
    assert table[3].tolist() == [30.0, 31.0, 32.0, 33.0, 34.0]


def test_missing_logits_stop_the_run(tiny_set):
    folder, _ = tiny_set
    with pytest.raises(ValueError, match="no logits"):
        distill.load_teacher_logits(folder / "teacher_logits.parquet", ["im0", "not-there"])


def test_dataset_hands_back_the_logit_of_the_crop_it_cut(tiny_set):
    folder, df = tiny_set
    table = distill.load_teacher_logits(folder / "teacher_logits.parquet", df["id"])
    dataset = distill.FiveCropDataset(df, table, damage=lambda im: im, to_tensor=transforms.PILToTensor())
    torch.manual_seed(0)
    seen = set()
    for _ in range(40):
        x, label, image_id, logit = dataset[3]
        which = int(round(logit.item() - 30))
        seen.add(which)
        with Image.open(df["path"][3]) as im:
            expected = im.convert("RGB").crop(distill.crop_box(distill.CROPS[which], *im.size))
        assert torch.equal(x, transforms.PILToTensor()(expected))
        assert (label, image_id) == (1, "im3")
    assert seen == set(range(5))  # every crop gets sampled


def test_damage_is_applied_before_the_crop(tiny_set):
    folder, df = tiny_set
    table = distill.load_teacher_logits(folder / "teacher_logits.parquet", df["id"])
    sizes = []

    def spy(im):
        sizes.append(im.size)
        return im

    distill.FiveCropDataset(df, table, damage=spy, to_tensor=transforms.PILToTensor())[0]
    assert sizes == [(256, 256)]


def test_image_smaller_than_the_crop_stops_the_run(tmp_path):
    path = tmp_path / "small.png"
    Image.new("RGB", (256, 200)).save(path)
    df = pd.DataFrame([{"id": "small", "split": "train", "label": 0, "path": str(path)}])
    dataset = distill.FiveCropDataset(df, torch.zeros(1, 5), damage=lambda im: im, to_tensor=transforms.PILToTensor())
    with pytest.raises(ValueError, match="256x200, too small for a 224 crop"):
        dataset[0]


def stand_in_loss(student_logits, teacher_logits, labels, alpha, temperature):
    """Plain loss against the labels, so the tests of the plumbing do not depend on distill_loss."""
    return torch.nn.functional.binary_cross_entropy_with_logits(student_logits, labels)


def run_config(folder, **changes):
    base = {
        "model": "atto", "pretrained": False, "device": "cpu", "batch_size": 4, "epochs": 1,
        "manifest": str(folder / "manifest.parquet"), "runs_dir": str(folder / "runs"),
        "teacher_logits": str(folder / "teacher_logits.parquet"), "run_id": "student",
    }  # fmt: skip
    return OmegaConf.merge(OmegaConf.create(DEFAULTS), base, changes)


def test_distillation_run_trains_resumes_and_records_taught(tiny_set, monkeypatch, capsys):
    folder, _ = tiny_set
    monkeypatch.setattr(train_module, "distill_loss", stand_in_loss)
    run_dir = train(run_config(folder))
    assert OmegaConf.load(run_dir / "config.yaml").taught is True
    assert torch.load(run_dir / "checkpoint.pt")["epoch"] == 1

    train(run_config(folder, epochs=2))  # same run id: picks up after epoch 1
    assert "resuming student at epoch 2" in capsys.readouterr().out
    assert torch.load(run_dir / "checkpoint.pt")["epoch"] == 2


def test_control_run_is_not_taught(tiny_set, monkeypatch):
    folder, _ = tiny_set
    monkeypatch.setattr(train_module, "distill_loss", stand_in_loss)
    run_dir = train(run_config(folder, run_id="control", alpha=0))
    assert OmegaConf.load(run_dir / "config.yaml").taught is False


def test_untaught_run_still_trains(tiny_set):
    folder, _ = tiny_set
    run_dir = train(run_config(folder, run_id="ladder", teacher_logits=None))
    assert OmegaConf.load(run_dir / "config.yaml").taught is False


def test_alpha_zero_is_plain_bce():
    student = torch.tensor([2.0, -1.0, 0.5])
    teacher = torch.tensor([3.0, -2.0, 1.0])
    labels = torch.tensor([1.0, 0.0, 1.0])
    plain = torch.nn.BCEWithLogitsLoss()(student, labels)
    ours = distill.distill_loss(student, teacher, labels, 0, 2)
    assert torch.isclose(ours, plain)


def test_loss_matches_the_roadmap_formula_worked_by_hand():
    """The roadmap's formula in plain arithmetic, at the alpha and T the runs use:

    (1 - alpha) * BCE(student, label) + alpha * T^2 * BCE(sigmoid(student / T), sigmoid(teacher / T))
    """
    students, teachers, labels = [2.0, -1.0, 0.5], [3.0, -2.0, 1.0], [1.0, 0.0, 1.0]
    alpha, temperature = 0.5, 2.0

    def sigmoid(z):
        return 1 / (1 + math.exp(-z))

    def bce(p, target):
        return -(target * math.log(p) + (1 - target) * math.log(1 - p))

    label_part = sum(bce(sigmoid(s), y) for s, y in zip(students, labels)) / 3
    teacher_part = sum(bce(sigmoid(s / temperature), sigmoid(t / temperature)) for s, t in zip(students, teachers)) / 3
    expected = (1 - alpha) * label_part + alpha * temperature**2 * teacher_part

    as_tensors = [torch.tensor(values) for values in (students, teachers, labels)]
    ours = distill.distill_loss(*as_tensors, alpha, temperature)
    assert ours.item() == pytest.approx(expected, rel=1e-5)
