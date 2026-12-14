"""aigi.distill_stats on made-up scores where the right answer is known."""

import numpy as np
import pandas as pd
import pytest

from aigi import distill_stats
from aigi.metrics import auroc

TEACHER = "made-base-s0-lr5e5"


def shift(arm, model, condition):
    """How far apart the two classes are. Teaching helps Atto under JPEG 50 and nothing else.
    Five fixed crops cost every student a little. The teacher is far ahead."""
    if arm == "teacher":
        return 3.0
    base = 1.0 if arm == "original" else 0.8
    return base + (1.0 if (arm, model, condition) == ("taught", "atto", "jpeg50") else 0.0)


def made_up_scores(n=800, seeds=(0, 1, 2), with_original=True, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]
    ids = [f"img-{i:04d}" for i in range(n)]
    runs = [("teacher", "base", 0, TEACHER)]
    for arm in ["taught", "control"] + (["original"] if with_original else []):
        for model in distill_stats.STUDENTS:
            for s in seeds:
                runs.append((arm, model, s, f"made-{model}-s{s}" if arm == "original" else f"made-{model}-{arm}-s{s}"))
    rows = []
    for arm, model, _, run_id in runs:
        noise = rng.normal(size=n)  # one draw per run: its conditions differ only by the planted shift
        for condition in ["clean", "jpeg50"]:
            rows.append(pd.DataFrame({"run_id": run_id, "test_set": "commfor_eval", "condition": condition, "id": ids,
                                      "label": labels, "score": noise + shift(arm, model, condition) * labels}))
    return pd.concat(rows, ignore_index=True)


def test_arm_of():
    assert distill_stats.arm_of("big500koi-atto-taught-s0") == "taught"
    assert distill_stats.arm_of("big500koi-pico-control-s2") == "control"
    assert distill_stats.arm_of("big500koi-atto-s1") == "original"


def test_the_tables_find_the_planted_answers():
    scores = made_up_scores()
    got = distill_stats.tables(scores, TEACHER, n_resamples=300)

    gain = got["gain"].set_index(["model", "condition"])
    assert gain.loc[("atto", "jpeg50"), "outcome"] == "difference" and gain.loc[("atto", "jpeg50"), "estimate"] > 0
    # the same number from aigi.metrics, seed by seed
    def one(run_id, condition):
        g = scores[(scores.run_id == run_id) & (scores.condition == condition)]
        return auroc(g.label, g.score)
    want = np.mean([one(f"made-atto-taught-s{s}", "jpeg50") - one(f"made-atto-control-s{s}", "jpeg50") for s in range(3)])
    assert gain.loc[("atto", "jpeg50"), "estimate"] == pytest.approx(want)
    assert gain.loc[("pico", "jpeg50"), "outcome"] != "difference" and gain.loc[("atto", "clean"), "outcome"] != "difference"

    h2 = got["gain_damaged_minus_clean"].set_index("model")
    assert h2.loc["atto", "outcome"] == "difference" and h2.loc["atto", "estimate"] > 0
    assert h2.loc["pico", "outcome"] != "difference"

    h3 = got["gain_atto_minus_pico"].set_index("condition")
    assert h3.loc["jpeg50", "outcome"] == "difference" and h3.loc["jpeg50", "estimate"] > 0
    assert h3.loc["clean", "outcome"] != "difference"

    gap = got["gap_closed"].set_index(["model", "condition"])
    row = gap.loc[("atto", "jpeg50")]
    assert row.teacher == pytest.approx(one(TEACHER, "jpeg50")) and row.teacher_lead > 0.02
    assert row.gap_closed == pytest.approx(gain.loc[("atto", "jpeg50"), "estimate"] / row.teacher_lead)
    assert 0 < row.gap_closed_low < row.gap_closed < row.gap_closed_high < 1

    cost = got["five_crop_cost"].set_index(["model", "condition"])
    assert (cost["estimate"] < 0).all() and len(cost) == 4


def test_gap_closed_is_blank_when_the_teacher_does_not_lead():
    scores = made_up_scores()
    # Make the teacher no better than a control.
    control = scores[scores.run_id == "made-pico-control-s0"].assign(run_id="weak-teacher-base-s0")
    got = distill_stats.tables(pd.concat([scores, control]), "weak-teacher-base-s0", n_resamples=100)
    gap = got["gap_closed"]
    blank = gap[(gap.model == "pico")]
    assert blank.gap_closed.isna().all() and blank.note.str.startswith("blank").all()


def test_without_the_original_runs_and_with_bad_input():
    scores = made_up_scores(n=300, with_original=False)
    got = distill_stats.tables(scores, TEACHER, n_resamples=50)
    assert got["five_crop_cost"].empty and len(got["gain"]) == 4
    with pytest.raises(ValueError, match="teacher"):
        distill_stats.tables(scores, "no-such-run", n_resamples=10)
    with pytest.raises(ValueError, match="same seeds"):
        distill_stats.tables(scores[scores.run_id != "made-pico-taught-s2"], TEACHER, n_resamples=10)


def test_main_writes_the_tables(tmp_path, capsys):
    folder = tmp_path / "results"
    folder.mkdir()
    made_up_scores(n=200).to_parquet(folder / "scores.parquet", index=False)
    distill_stats.main(["--scores", str(folder), "--teacher", TEACHER, "--order", "input", "--out", str(tmp_path / "out"), "--resamples", "50"])
    written = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert written == ["five_crop_cost.csv", "gain.csv", "gain_atto_minus_pico.csv", "gain_damaged_minus_clean.csv", "gap_closed.csv"]
    assert (pd.read_csv(tmp_path / "out" / "gain.csv").order == "input").all()
    assert "19 runs read" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no scores"):  # no such test set
        distill_stats.main(["--scores", str(folder), "--teacher", TEACHER, "--order", "input", "--out", str(tmp_path / "o"),
                            "--test-sets", "openfake", "--resamples", "5"])
    got = distill_stats.main(["--scores", str(folder), "--teacher", TEACHER, "--order", "input", "--out", str(tmp_path / "o"),
                              "--test-sets", "commfor_eval", "--resamples", "5"])
    assert set(got["gain"].test_set) == {"commfor_eval"}
