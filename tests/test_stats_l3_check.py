"""Task L3 (plan rule 10): an independent check of aigi.stats, by someone who did not write
it. Will's own tests in test_stats.py cover the happy path on random-normal planted ladders;
this file deliberately uses different, hand-verifiable scenarios instead of re-running his:

- exact AUROCs (0.5 for a full tie, 1.0 for perfect separation) that can be checked by hand,
  not just against aigi.metrics.auroc, run through the full LadderScores/tables() pipeline
  rather than the lower-level Ranking class Will's tests exercise directly.
- a case built so one seed's per-seed difference is exactly zero, to confirm the per-seed
  sign-agreement gate (rule 4) is wired correctly through clean_size_effect_rows end to end,
  not only in an isolated call to compare().
- the exact boundary values of rule 4's 0.02 threshold and rule 6's 0.10 limit, which
  Will's own tests check with values clearly inside or outside but not touching the line.
"""

import numpy as np
import pandas as pd
import pytest

from aigi import stats
from aigi.metrics import auroc

LABELS = np.array([0, 0, 0, 0, 1, 1, 1, 1])  # 4 reals, 4 fakes
IDS = [f"img{i}" for i in range(8)]
SEPARATED = np.array([0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0])  # AUROC = 1.0, no ties
TIED = np.full(8, 5.0)  # every image scores the same: AUROC = 0.5 by symmetry


def test_the_two_hand_computable_aurocs_agree_with_metrics():
    # Sanity check on the ground truth itself before trusting it as an oracle below.
    assert auroc(LABELS, SEPARATED) == 1.0
    assert auroc(LABELS, TIED) == 0.5


def ladder(per_model_condition: dict) -> pd.DataFrame:
    """A full four-model, three-seed ladder. Every model gets the same scores in every seed,
    since these checks are about the pipeline's wiring, not about seed-to-seed variation."""
    rows = []
    for model in stats.MODELS:
        by_condition = per_model_condition.get(model, per_model_condition["_default"])
        for seed in (0, 1, 2):
            for condition, scores in by_condition.items():
                rows.append(pd.DataFrame({"run_id": f"check-{model}-s{seed}", "test_set": "t",
                                           "condition": condition, "id": IDS, "label": LABELS, "score": scores}))
    return pd.concat(rows, ignore_index=True)


def test_exact_auroc_drop_and_how_small_when_every_model_is_over_the_limit():
    scores = ladder({"_default": {"clean": SEPARATED, "jpeg50": TIED}})
    got = stats.tables(scores, n_resamples=50)

    aurocs = got["aurocs"].set_index(["model", "condition"])["auroc"]
    for model in stats.MODELS:
        assert aurocs[(model, "clean")] == 1.0
        assert aurocs[(model, "jpeg50")] == 0.5

    drop = got["damage_drop"].set_index(["model", "condition"])
    for model in stats.MODELS:
        row = drop.loc[(model, "jpeg50")]
        assert row["estimate"] == pytest.approx(0.5) and row["low"] == pytest.approx(0.5) and row["high"] == pytest.approx(0.5)
        assert row["outcome"] == "difference"
        assert row["against_0.10_limit"] == "over"
        assert not row["red_flag_damage_helps"]

    # Every model is over the 0.10 limit, so no model qualifies as "inside" at any size.
    how_small = got["how_small"].set_index("condition")["smallest_model_inside"]
    assert how_small["jpeg50"] == "no tested model stays inside the limit"

    # Every model has the identical clean AUROC and the identical drop, so every pairwise
    # comparison between sizes is exactly zero: a null result, end to end.
    size_effect = got["clean_size_effect"]
    assert (size_effect["estimate"] == 0).all() and (size_effect["outcome"] == "no meaningful difference").all()
    drop_diff = got["drop_difference"]
    assert (drop_diff["estimate"] == 0).all() and (drop_diff["outcome"] == "no meaningful difference").all()


def test_one_seed_at_exactly_zero_blocks_a_difference_even_with_a_tight_excluding_interval():
    # pico is perfectly separated in every seed (AUROC 1.0, 1.0, 1.0). base ties in two seeds
    # (0.5, 0.5) and is also perfectly separated in the third (1.0), so the per-seed difference
    # is [0.5, 0.5, 0.0]: two seeds clearly favor pico, the third shows no difference at all.
    # Nothing here is random, so the bootstrap interval is a single point at the seed mean,
    # 0.333, which excludes zero and clears 0.02 by a wide margin - and the outcome must still
    # be "open", not "difference", because the sign does not agree in every seed.
    # A second, undamaged-feeling condition is included only because the pipeline's how_small
    # step assumes at least one non-clean condition exists; its drop is zero everywhere and
    # plays no part in the assertions below.
    scores = ladder({
        "_default": {"clean": SEPARATED, "jpeg50": SEPARATED},
        "base": {"clean": TIED, "jpeg50": TIED},  # overwritten per seed below
    })
    # base's third seed needs to differ from its own first two, so build it seed by seed.
    rows = [scores[scores["run_id"] != "check-base-s2"]]
    for condition in ["clean", "jpeg50"]:
        rows.append(pd.DataFrame({"run_id": "check-base-s2", "test_set": "t", "condition": condition,
                                   "id": IDS, "label": LABELS, "score": SEPARATED}))
    scores = pd.concat(rows, ignore_index=True)

    got = stats.tables(scores, n_resamples=50)
    row = got["clean_size_effect"].set_index(["model", "against"]).loc[("pico", "base")]
    assert row["per_seed"] == "+0.5000 +0.5000 +0.0000"
    assert not row["same_sign_in_every_seed"]
    assert row["low"] == pytest.approx(1 / 3) and row["high"] == pytest.approx(1 / 3)  # tight, excludes zero
    assert row["estimate"] == pytest.approx(1 / 3)
    assert row["outcome"] == "open"  # not "difference", despite a single-point, zero-excluding interval


def test_compare_boundary_exactly_at_the_meaningful_threshold_is_a_difference():
    # abs(estimate) >= 0.02 is written with "at least", so landing exactly on 0.02 must count.
    centered = np.linspace(-0.0001, 0.0001, 500)
    assert stats.compare([0.02, 0.02, 0.02], 0.02 + centered)["outcome"] == "difference"


def test_compare_boundary_touching_both_sides_of_the_threshold_is_open_not_no_difference():
    # An interval that reaches exactly to -0.02 and 0.02 is not "entirely inside" that band
    # (the rule is a strict <), so it must fall to "open", not "no meaningful difference".
    # Enough mass repeated exactly at each boundary that the 2.5th/97.5th percentile land on
    # it exactly, rather than just inside it as a plain linspace's percentile would.
    resampled = np.r_[np.full(50, -0.02), np.linspace(-0.0199, 0.0199, 900), np.full(50, 0.02)]
    outcome = stats.compare([0.001, -0.001, 0.0005], resampled)
    assert outcome["low"] == pytest.approx(-0.02) and outcome["high"] == pytest.approx(0.02)
    assert outcome["outcome"] == "open"


def test_within_limit_exact_boundary_is_open_not_inside_or_over():
    assert stats.within_limit(0.10, 0.10) == "open"
