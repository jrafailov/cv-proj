import numpy as np
import pytest
import torch
from PIL import Image

from aigi import augment
from aigi.train import epoch_batches


@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))


@pytest.mark.parametrize("damage", augment.DAMAGES)
def test_damage_keeps_size_and_changes_pixels(img, damage):
    torch.manual_seed(0)
    out = damage(img)
    assert out.size == img.size
    assert np.abs(np.asarray(out, dtype=int) - np.asarray(img, dtype=int)).mean() > 1


def test_prob_zero_leaves_image_alone(img):
    assert augment.RandomDamage(prob=0)(img) is img


def test_prob_one_always_damages(img):
    torch.manual_seed(0)
    damage = augment.RandomDamage(prob=1)
    for _ in range(10):
        assert not np.array_equal(np.asarray(damage(img)), np.asarray(img))


def test_damage_rate_is_about_half(img):
    torch.manual_seed(0)
    damage = augment.RandomDamage(prob=0.5)
    damaged = sum(damage(img) is not img for _ in range(400))
    assert 160 < damaged < 240


def test_epoch_batches_cover_every_image_once():
    batches = epoch_batches(n=103, batch_size=10, seed=0, epoch=0, drop_last=False)
    assert sorted(i for b in batches for i in b) == list(range(103))
    assert len(epoch_batches(n=103, batch_size=10, seed=0, epoch=0, drop_last=True)) == 10


def test_epoch_batches_repeat_for_resume():
    first = epoch_batches(n=103, batch_size=10, seed=0, epoch=3, drop_last=True)
    again = epoch_batches(n=103, batch_size=10, seed=0, epoch=3, drop_last=True)
    assert first == again
    assert first != epoch_batches(n=103, batch_size=10, seed=0, epoch=4, drop_last=True)
    assert first != epoch_batches(n=103, batch_size=10, seed=1, epoch=3, drop_last=True)
