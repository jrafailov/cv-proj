"""The table code of scripts/shrink_factor_saved_scores.py, on made-up manifests and scores."""

import numpy as np
import pandas as pd
import pytest

import shrink_factor_saved_scores as saved


def test_shrink_is_the_short_side_over_256_and_missing_sizes_come_from_the_index():
    manifest = pd.DataFrame({"id": ["a", "b"], "width": [512, 300], "height": [768, 1000]})
    assert saved.with_shrink(manifest, None)["shrink"].tolist() == [2.0, 300 / 256]
    index = pd.DataFrame({"id": ["b", "a", "c"], "width": [1024, 256, 9], "height": [2048, 256, 9]})
    assert saved.with_shrink(manifest[["id"]], index)["shrink"].tolist() == [1.0, 4.0]
    with pytest.raises(ValueError, match="no original size"):
        saved.with_shrink(pd.DataFrame({"id": ["a", "z"]}), index)


def manifest(shrink_of_fakes, shrink_of_reals, n=200):
    """n reals and n fakes, every tenth row in the practice split."""
    labels = np.repeat([0, 1], n)
    split = np.where(np.arange(2 * n) % 10 == 0, "practice", "train")
    return pd.DataFrame({"label": labels, "split": split, "shrink": np.where(labels == 1, shrink_of_fakes, shrink_of_reals)})


def test_cue_in_data_finds_a_shrink_factor_that_separates_the_labels():
    train_sets = {"told apart": manifest(1.0, 4.0), "the same": manifest(2.0, 2.0)}
    table = saved.cue_in_data(train_sets, {"test": manifest(1.0, 4.0, n=30)}, seed=0)
    assert table[["fit_on", "scored_on", "n"]].values.tolist() == [
        ["told apart", "practice", 40], ["told apart", "test", 60], ["the same", "practice", 40], ["the same", "test", 60],
    ]  # fmt: skip
    assert table["auroc"].tolist() == [1.0, 1.0, 0.5, 0.5]


def results_folder(folder):
    """One run with threshold 0, scored on four clean test images and one damaged."""
    folder.mkdir()
    pd.DataFrame({"run_id": ["r", "r"], "model": "atto", "seed": 0, "threshold": 0.0, "condition": ["clean", "jpeg50"]}).to_parquet(
        folder / "results.parquet"
    )
    pd.DataFrame(
        {"run_id": "r", "test_set": ["commfor_eval"] * 5 + ["practice"], "condition": ["clean"] * 4 + ["jpeg50", "clean"],
         "id": ["a", "b", "c", "d", "a", "p"], "label": [0, 0, 1, 1, 0, 0], "score": [1.0, -1.0, 2.0, -2.0, 9.0, 9.0]}
    ).to_parquet(folder / "scores.parquet")  # fmt: skip
    return folder


def test_calls_keeps_clean_rows_of_the_test_sets_and_compares_with_the_runs_threshold(tmp_path):
    test_set = pd.DataFrame(
        {"id": list("abcd"), "shrink": [1.0, 1.2, 7.0, 0.5], "generator": ["g1", "g1", "g2", "g2"],
         "real_source": ["coco", "ffhq", "coco", "ffhq"]}
    )  # fmt: skip
    rows = saved.calls(results_folder(tmp_path / "results"), {"commfor_eval": test_set}).set_index("id")
    assert sorted(rows.index) == list("abcd")
    assert rows["called_fake"].to_dict() == {"a": True, "b": False, "c": True, "d": False}
    assert rows["bin"].to_dict() == {"a": "[1.0, 1.5)", "b": "[1.0, 1.5)", "c": "[6.0, inf)", "d": "[0.0, 1.0)"}
    assert rows["source"].to_dict() == {"a": "coco", "b": "ffhq", "c": "coco", "d": "ffhq"}
    assert (rows["model"] == "atto").all() and (rows["seed"] == 0).all()
    # A manifest with no `real_source` column gives its `generator` as the source.
    rows = saved.calls(tmp_path / "results", {"commfor_eval": test_set.drop(columns="real_source")}).set_index("id")
    assert rows["source"].to_dict() == {"a": "g1", "b": "g1", "c": "g2", "d": "g2"}


def test_share_called_fake_and_its_spread_over_the_bins_with_enough_rows():
    rows = pd.DataFrame(
        {"ladder": "50K", "model": "atto", "seed": 0, "run_id": "r", "test_set": "commfor_eval", "label": 0,
         "bin": ["low"] * 4 + ["mid"] * 4 + ["high"],
         "called_fake": [True, False, False, False, True, True, True, False, True]}
    )  # fmt: skip
    by_bin = saved.share_called_fake(rows, ["bin"]).set_index("bin")
    assert by_bin["n"].to_dict() == {"high": 1, "low": 4, "mid": 4}
    assert by_bin["share"].to_dict() == {"high": 1.0, "low": 0.25, "mid": 0.75}
    spread = saved.spread(by_bin.reset_index(), min_rows=4)
    assert len(spread) == 1
    # The one-image bin, where every image is called fake, is left out.
    assert spread.iloc[0][["low", "high", "bins", "spread"]].tolist() == [25.0, 75.0, 2, 50.0]
