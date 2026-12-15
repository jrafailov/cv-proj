import pandas as pd
import pytest

from make_figure4 import CONDITION_ORDER, MODELS, TEST_SETS, condition_labels, main


def test_social_is_jpeg_80_in_input_order_only():
    # the 1080-pixel cap never applies to a 256 crop, so input order's social is JPEG 80
    assert condition_labels("input")["social"] == "JPEG 80"
    assert condition_labels("platform")["social"] == "social"
    # every other label is the same regardless of order
    for condition in ["clean", "downscale", "jpeg50"]:
        assert condition_labels("input")[condition] == condition_labels("platform")[condition]


def made_up_gain(drop_cell=None):
    rows = []
    for test_set in TEST_SETS:
        for condition in CONDITION_ORDER:
            for model in MODELS:
                if (test_set, condition, model) == drop_cell:
                    continue
                rows.append({"order": "input", "test_set": test_set, "condition": condition, "model": model,
                             "estimate": 0.01, "low": 0.005, "high": 0.015, "outcome": "difference"})
    return pd.DataFrame(rows)


def test_main_writes_a_figure(tmp_path):
    gain = tmp_path / "gain.csv"
    made_up_gain().to_csv(gain, index=False)
    out = tmp_path / "figure4.png"
    main(["--gain", str(gain), "--out", str(out)])
    assert out.exists() and out.stat().st_size > 0


def test_main_rejects_a_table_missing_a_cell(tmp_path):
    gain = tmp_path / "gain.csv"
    made_up_gain(drop_cell=("openfake", "jpeg50", "pico")).to_csv(gain, index=False)
    with pytest.raises(SystemExit, match="missing"):
        main(["--gain", str(gain), "--out", str(tmp_path / "figure4.png")])
