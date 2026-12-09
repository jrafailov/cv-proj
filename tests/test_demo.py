import numpy as np
import pytest
from omegaconf import OmegaConf
from PIL import Image

from aigi.demo import run_demo
from aigi.models import create_model


@pytest.fixture
def tiny_run(tmp_path):
    """A real atto run, untrained weights, saved the way train.py saves one."""
    run_dir = tmp_path / "runs" / "atto-demo"
    run_dir.mkdir(parents=True)
    model = create_model("atto", pretrained=False)
    import torch

    torch.save({"model": model.state_dict()}, run_dir / "checkpoint.pt")
    OmegaConf.save({"run_id": "atto-demo", "model": "atto", "git_commit": "test", "git_dirty": False}, run_dir / "config.yaml")
    return run_dir


@pytest.fixture
def tiny_image(tmp_path):
    path = tmp_path / "image.jpg"
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)).save(path, quality=95)
    return path


def test_run_demo_covers_every_model_and_condition(tiny_run, tiny_image):
    table = run_demo(tiny_image, runs={"atto": str(tiny_run)}, device_name="cpu")
    assert set(table["condition"]) == {"clean", "jpeg50", "downscale", "social"}
    assert len(table) == 4
    assert table["score"].notna().all()
    assert table["p_fake"].between(0, 1).all()


def test_run_demo_p_fake_is_sigmoid_of_score(tiny_run, tiny_image):
    table = run_demo(tiny_image, runs={"atto": str(tiny_run)}, device_name="cpu")
    import torch

    expected = torch.sigmoid(torch.tensor(table["score"].to_numpy())).numpy()
    assert table["p_fake"].to_numpy() == pytest.approx(expected, abs=1e-6)


def test_run_demo_handles_an_image_that_is_not_already_a_256_crop(tiny_run, tmp_path):
    # a raw, oddly-sized original, not a pre-built 256 crop - CenterCrop(224) alone would
    # cut a tiny unrepresentative patch out of this; run_demo must resize first
    path = tmp_path / "large.jpg"
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 255, (1200, 900, 3), dtype=np.uint8)).save(path, quality=95)

    table = run_demo(path, runs={"atto": str(tiny_run)}, device_name="cpu")
    assert len(table) == 4
    assert table["score"].notna().all()
