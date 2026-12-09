import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from aigi.errors_by_group import (
    build_report,
    build_source_breakdown,
    generator_vs_source_table,
    group_error_table,
    practice_threshold,
)


def _group_df():
    rows = [
        {"label": 0, "score": 0.1, "generator": "A"},
        {"label": 0, "score": 0.2, "generator": "A"},
        {"label": 0, "score": 0.3, "generator": "A"},
        {"label": 0, "score": 0.6, "generator": "B"},
        {"label": 0, "score": 0.7, "generator": "B"},
        {"label": 1, "score": 0.9, "generator": "X"},
        {"label": 1, "score": 0.8, "generator": "X"},
        {"label": 1, "score": 0.1, "generator": "Y"},
        {"label": 1, "score": 0.2, "generator": "Y"},
    ]
    return pd.DataFrame(rows)


def test_fpr_per_real_source():
    # real_source isn't in this frame, so it falls back to the shared generator column
    table = group_error_table(_group_df(), threshold=0.5)
    real_a = table[table["group"] == "A"].iloc[0]
    real_b = table[table["group"] == "B"].iloc[0]
    assert real_a["kind"] == "real_source"
    assert real_a["fpr"] == pytest.approx(0.0)  # all of A is under 0.5
    assert real_b["fpr"] == pytest.approx(1.0)  # all of B is over 0.5


def test_fnr_per_generator():
    table = group_error_table(_group_df(), threshold=0.5)
    gen_x = table[table["group"] == "X"].iloc[0]
    gen_y = table[table["group"] == "Y"].iloc[0]
    assert gen_x["kind"] == "generator"
    assert gen_x["fnr"] == pytest.approx(0.0)  # X is caught every time
    assert gen_y["fnr"] == pytest.approx(1.0)  # Y is missed every time


def test_generator_auroc_matches_sklearn_against_every_real():
    df = _group_df()
    table = group_error_table(df, threshold=0.5)
    reals = df[df["label"] == 0]
    for gen in ["X", "Y"]:
        fakes = df[(df["label"] == 1) & (df["generator"] == gen)]
        combined = pd.concat([fakes, reals])
        expected = roc_auc_score(combined["label"], combined["score"])
        got = table[table["group"] == gen]["auroc"].iloc[0]
        assert got == pytest.approx(expected)


def test_auroc_never_computed_for_a_real_source_alone():
    table = group_error_table(_group_df(), threshold=0.5)
    assert table[table["kind"] == "real_source"]["auroc"].isna().all()


def test_real_source_column_used_when_present_not_generator():
    # like Eval: generator is garbage for real rows, real_source is the one that matters
    df = pd.DataFrame(
        [
            {"label": 0, "score": 0.1, "real_source": "coco", "generator": "DFGAN"},
            {"label": 0, "score": 0.6, "real_source": "LAION", "generator": "GALIP"},
            {"label": 1, "score": 0.9, "real_source": pd.NA, "generator": "X"},
        ]
    )
    table = group_error_table(df, threshold=0.5)
    assert set(table[table["kind"] == "real_source"]["group"]) == {"coco", "LAION"}
    assert "DFGAN" not in set(table["group"])


def _mixed_pool_df():
    """A generator that looks exactly chance-level (0.5) pooled, but is perfect against one
    real source and completely wrong-direction against another - the misleading-pool scenario
    Will's flux.2-klein-9b investigation found (pooled 0.478, ~0.65-0.71 against one real
    source, ~0.33-0.45 against the other)."""
    rows = []
    for s in [0.1, 0.2, 0.3]:
        rows.append({"label": 0, "score": s, "real_source": "easy_src", "generator": "n/a"})
    for s in [0.7, 0.8, 0.9]:
        rows.append({"label": 0, "score": s, "real_source": "hard_src", "generator": "n/a"})
    for _ in range(3):
        rows.append({"label": 1, "score": 0.5, "real_source": pd.NA, "generator": "mixed_gen"})
    return pd.DataFrame(rows)


def test_generator_vs_source_table_reveals_what_pooled_auroc_hides():
    df = _mixed_pool_df()
    pooled = group_error_table(df, threshold=0.5)
    gen_row = pooled[pooled["group"] == "mixed_gen"].iloc[0]
    assert gen_row["auroc"] == pytest.approx(0.5)  # looks exactly chance-level, pooled

    by_source = generator_vs_source_table(df)
    easy = by_source[(by_source["generator"] == "mixed_gen") & (by_source["real_source"] == "easy_src")].iloc[0]
    hard = by_source[(by_source["generator"] == "mixed_gen") & (by_source["real_source"] == "hard_src")].iloc[0]
    assert easy["auroc"] == pytest.approx(1.0)  # perfectly separated from the easy source
    assert hard["auroc"] == pytest.approx(0.0)  # completely wrong direction against the hard source


def test_generator_vs_source_table_matches_sklearn():
    df = _group_df()
    by_source = generator_vs_source_table(df)
    reals = df[df["label"] == 0]
    for gen in ["X", "Y"]:
        for src in ["A", "B"]:
            fakes = df[(df["label"] == 1) & (df["generator"] == gen)]
            src_reals = reals[reals["generator"] == src]
            expected = roc_auc_score(
                pd.concat([fakes, src_reals])["label"], pd.concat([fakes, src_reals])["score"]
            )
            got = by_source[(by_source["generator"] == gen) & (by_source["real_source"] == src)]["auroc"].iloc[0]
            assert got == pytest.approx(expected)


def test_build_source_breakdown_covers_every_run_test_set_condition():
    scores = pd.DataFrame(
        {
            "run_id": ["r1"] * 4,
            "test_set": ["practice", "practice", "eval", "eval"],
            "condition": ["clean"] * 4,
            "id": ["p0", "p1", "e0", "e1"],
            "label": [0, 0, 0, 1],
            "score": [0.1, 0.9, 0.2, 0.8],
        }
    )
    manifests = {
        "practice": pd.DataFrame({"id": ["p0", "p1"], "generator": ["A", "A"]}),
        "eval": pd.DataFrame({"id": ["e0", "e1"], "generator": ["B", "gen1"]}),
    }
    table = build_source_breakdown(scores, manifests, target_fpr=0.5)
    eval_rows = table[table["test_set"] == "eval"]
    assert set(eval_rows["generator"]) == {"gen1"}
    assert set(eval_rows["real_source"]) == {"B"}
    assert (eval_rows["run_id"] == "r1").all()


def test_practice_threshold_ignores_other_test_sets_and_conditions():
    scores = pd.DataFrame(
        {
            "run_id": ["r1"] * 6,
            "test_set": ["practice", "practice", "practice", "practice", "eval", "eval"],
            "condition": ["clean", "clean", "clean", "clean", "clean", "jpeg50"],
            "id": ["p0", "p1", "p2", "p3", "e0", "e1"],
            "label": [0, 0, 0, 0, 0, 1],
            "score": [0.1, 0.2, 0.3, 0.9, 0.95, 0.05],
        }
    )
    threshold = practice_threshold(scores, "r1", target_fpr=0.25)
    practice_reals = np.array([0.1, 0.2, 0.3, 0.9])
    assert np.mean(practice_reals > threshold) == pytest.approx(0.25)


def test_practice_threshold_needs_practice_clean_rows():
    scores = pd.DataFrame(
        {"run_id": ["r1"], "test_set": ["eval"], "condition": ["clean"], "id": ["e0"], "label": [0], "score": [0.5]}
    )
    with pytest.raises(ValueError):
        practice_threshold(scores, "r1")


def test_build_report_joins_manifest_and_uses_the_runs_own_threshold():
    scores = pd.DataFrame(
        {
            "run_id": ["r1"] * 4,
            "test_set": ["practice", "practice", "eval", "eval"],
            "condition": ["clean"] * 4,
            "id": ["p0", "p1", "e0", "e1"],
            "label": [0, 0, 0, 1],
            "score": [0.1, 0.9, 0.2, 0.8],
        }
    )
    manifests = {
        "practice": pd.DataFrame({"id": ["p0", "p1"], "generator": ["A", "A"]}),
        "eval": pd.DataFrame({"id": ["e0", "e1"], "generator": ["B", "gen1"]}),
    }
    report = build_report(scores, manifests, target_fpr=0.5)
    eval_rows = report[report["test_set"] == "eval"]
    assert set(eval_rows["group"]) == {"B", "gen1"}
    assert (eval_rows["run_id"] == "r1").all()
    assert (eval_rows["threshold"] == eval_rows["threshold"].iloc[0]).all()  # one threshold per run


def test_build_report_errors_on_an_id_missing_from_the_manifest():
    scores = pd.DataFrame(
        {
            "run_id": ["r1"] * 3,
            "test_set": ["practice", "practice", "eval"],
            "condition": ["clean"] * 3,
            "id": ["p0", "p1", "e0"],
            "label": [0, 0, 1],
            "score": [0.1, 0.9, 0.8],
        }
    )
    manifests = {
        "practice": pd.DataFrame({"id": ["p0", "p1"], "generator": ["A", "A"]}),
        "eval": pd.DataFrame({"id": ["nope"], "generator": ["gen1"]}),
    }
    with pytest.raises(ValueError, match="generator"):
        build_report(scores, manifests)
