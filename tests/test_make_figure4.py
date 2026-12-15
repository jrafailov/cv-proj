import pandas as pd
import pytest

from make_figure4 import CONDITIONS, MODELS, TEST_SETS, main


def made_up_gain(drop_cell=None):
    rows = []
    for test_set in TEST_SETS:
        for condition in CONDITIONS:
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
