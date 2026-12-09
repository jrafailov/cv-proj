import pandas as pd
import pytest

from plot_fpr_by_source import fpr_by_source_and_model, model_of


@pytest.mark.parametrize(
    "run_id,expected",
    [
        ("big500k-atto-s0", "atto"),
        ("fix-big500k-base-s2-lr5e5", "base"),
        ("big500koi-pico-s1", "pico"),
        ("v2-nano-s0", "nano"),
    ],
)
def test_model_of(run_id, expected):
    assert model_of(run_id) == expected


def test_model_of_rejects_unrecognized_run_id():
    with pytest.raises(ValueError):
        model_of("some-other-run-s0")


def test_fpr_by_source_and_model_pivots_real_source_rows_only():
    report = pd.DataFrame(
        [
            {"run_id": "big500k-atto-s0", "test_set": "commfor_eval", "condition": "clean", "kind": "real_source",
             "group": "LAION", "fpr": 0.8, "auroc": None},
            {"run_id": "big500k-base-s0", "test_set": "commfor_eval", "condition": "clean", "kind": "real_source",
             "group": "LAION", "fpr": 0.7, "auroc": None},
            {"run_id": "big500k-atto-s0", "test_set": "commfor_eval", "condition": "clean", "kind": "generator",
             "group": "X", "fpr": None, "auroc": 0.9},
            {"run_id": "big500k-atto-s0", "test_set": "commfor_eval", "condition": "jpeg50", "kind": "real_source",
             "group": "LAION", "fpr": 0.99, "auroc": None},
        ]
    )
    pivot = fpr_by_source_and_model(report, condition="clean")
    assert pivot.loc["LAION\n(Eval)", "atto"] == pytest.approx(0.8)
    assert pivot.loc["LAION\n(Eval)", "base"] == pytest.approx(0.7)
    assert "pico" in pivot.columns  # every model column present even if empty


def test_fpr_by_source_and_model_keeps_the_same_source_name_separate_across_test_sets():
    # imagenet is a real source in both Eval and OpenFake - these must not be averaged together
    report = pd.DataFrame(
        [
            {"run_id": "big500k-atto-s0", "test_set": "commfor_eval", "condition": "clean", "kind": "real_source",
             "group": "imagenet", "fpr": 0.4, "auroc": None},
            {"run_id": "big500k-atto-s0", "test_set": "openfake", "condition": "clean", "kind": "real_source",
             "group": "imagenet", "fpr": 0.8, "auroc": None},
        ]
    )
    pivot = fpr_by_source_and_model(report, condition="clean")
    assert pivot.loc["imagenet\n(Eval)", "atto"] == pytest.approx(0.4)
    assert pivot.loc["imagenet\n(OpenFake)", "atto"] == pytest.approx(0.8)
    assert len(pivot) == 2  # not merged into one row
