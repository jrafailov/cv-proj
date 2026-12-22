"""scripts/report_numbers.py against the statistics tables in the repo."""

import re
from pathlib import Path

import pandas as pd
import pytest

import report_numbers

REPO = Path(__file__).resolve().parents[1]
STATISTICS = REPO / "docs" / "results" / "statistics"


def test_number_formats():
    assert report_numbers.number(0.80061) == "0.801"
    assert report_numbers.number(-0.0830) == "\\ensuremath{-}0.083"
    assert report_numbers.number(-0.0004) == "0.000"  # rounds to zero, so no minus sign
    assert report_numbers.number(0.0145, signed=True) == "+0.015"
    assert report_numbers.percent(0.1242) == "12" and report_numbers.percent(-0.330) == "\\ensuremath{-}33"


def test_one_needs_exactly_one_row():
    table = pd.DataFrame({"model": ["atto", "atto", "pico"], "value": [1, 2, 3]})
    assert report_numbers.one(table, model="pico").value == 3
    with pytest.raises(ValueError, match="found 2"):
        report_numbers.one(table, model="atto")
    with pytest.raises(ValueError, match="found 0"):
        report_numbers.one(table, model="nano")


def test_the_files_in_report_are_what_the_script_writes():
    for name, text in report_numbers.files(STATISTICS).items():
        assert (REPO / "report" / name).read_text() == text, f"report/{name} is stale: run scripts/report_numbers.py"


def test_macro_names_and_values():
    ladders, runs = report_numbers.ladder_tables(STATISTICS), report_numbers.run_tables(STATISTICS)
    values = report_numbers.macros(ladders, runs)
    confirmation = report_numbers.confirmation_macros(report_numbers.sample_tables(STATISTICS))
    assert not set(values) & set(confirmation) and all(re.fullmatch(r"[A-Za-z]+", name) for name in confirmation)
    assert len(confirmation) == 128 + 12 + 13  # AUROCs and size effects of two samples, then the agreement counts
    assert all(re.fullmatch(r"[A-Za-z]+", name) for name in values)  # LaTeX allows no digit in a macro name
    # AUROC 2 ladders x 2 orders x 2 sets x 4 models x 4 conditions, and so on down the docstring's list
    # +128 Novelty, same shape as Auroc; +16 NoveltyGenerators/Absent, one pair per ladder x order x test set
    assert len(values) == 128 + 96 + 72 + 12 + 64 + 48 + 32 + 64 + 128 + 16

    novelty = pd.read_csv(STATISTICS / "open-images-500k-input" / "novelty.csv")
    row = novelty[(novelty.test_set == "commfor_eval") & (novelty.model == "atto") & (novelty.condition == "clean")
                   & (novelty.fakes == "same_family") & (novelty.minus_fakes == "absent")].iloc[0]
    assert values["NoveltyOiInputEvalAttoClean"] == f"{row.estimate:.3f}"
    assert values["NoveltyGeneratorsOiInputEval"] == str(int(row.n_generators))
    assert values["NoveltyGeneratorsAbsentOiInputEval"] == str(int(row.n_generators_minus))

    aurocs = pd.read_csv(STATISTICS / "open-images-500k-input" / "aurocs.csv")
    row = aurocs[(aurocs.test_set == "commfor_eval") & (aurocs.model == "base") & (aurocs.condition == "clean")].iloc[0]
    assert values["AurocOiInputEvalBaseClean"] == f"{row.auroc:.3f}"

    gain = pd.read_csv(STATISTICS / "distillation-record-platform" / "gain.csv")
    row = gain[(gain.test_set == "openfake") & (gain.model == "atto") & (gain.condition == "jpeg50")].iloc[0]
    assert row.estimate < 0 and values["GainRecordPlatformOpenFakeAttoJpegFifty"] == f"\\ensuremath{{-}}{-row.estimate:.3f}"

    gap = pd.read_csv(STATISTICS / "distillation-record-input" / "gap_closed.csv")
    blank = gap[(gap.test_set == "openfake") & (gap.model == "pico") & (gap.condition == "downscale")].iloc[0]
    assert pd.isna(blank.gap_closed) and values["GapClosedRecordInputOpenFakePicoDownscale"] == "n/a"


def test_tables_mark_the_outcomes():
    ladders = report_numbers.ladder_tables(STATISTICS)
    text = report_numbers.size_and_damage_tex(ladders)
    effect = ladders[("Oi", "Input")]["clean_size_effect"]
    row = report_numbers.one(effect, test_set="commfor_eval", model="atto", against="base")
    assert row.outcome == "difference"
    assert f"Atto & {report_numbers.number(row.estimate)}$^{{\\ast}}$" in text
    assert text.count("\\\\") == 2 + 4 * (1 + 3)  # two header rows, then four blocks of a title and three models


def test_confirmation_counts_come_from_the_two_samples_tables():
    samples = report_numbers.sample_tables(STATISTICS)
    values = report_numbers.confirmation_macros(samples)
    # every pair of AUROCs, counted here from the files
    gaps, overlaps = [], 0
    for ladder in report_numbers.LADDERS.values():
        for order in report_numbers.ORDERS.values():
            first = pd.read_csv(STATISTICS / f"l4-first-shared-{ladder}-{order}" / "aurocs.csv").set_index(["model", "condition"])
            new = pd.read_csv(STATISTICS / f"l4-confirmation-{ladder}-{order}" / "aurocs.csv").set_index(["model", "condition"])
            assert set(first.test_set) == set(new.test_set) == {"openfake"}
            gaps += list((new.auroc - first.auroc).abs())
            overlaps += int(((new.low <= first.high) & (first.low <= new.high)).sum())
    assert values["ConfirmAurocCells"] == str(len(gaps)) == "64" and values["ConfirmAurocOverlap"] == str(overlaps)
    assert values["ConfirmAurocGapMax"] == f"{max(gaps):.3f}" and values["ConfirmAurocGapMin"] == f"{min(gaps):.3f}"
    assert int(values["ConfirmDropSameSign"]) <= int(values["ConfirmDropComparisons"]) == 18
    assert int(values["ConfirmLimitSame"]) <= int(values["ConfirmLimitCells"]) == 24
    assert int(values["ConfirmCleanBaseAhead"]) <= int(values["ConfirmCleanComparisons"]) == 6
    text = report_numbers.confirmation_tex(samples)
    assert f"Base & {values['AurocFirstSharedOiInputBaseClean']} & {values['AurocConfirmOiInputBaseClean']} &  &  \\\\" in text


def test_further_macros_come_from_the_new_tables():
    ladders = report_numbers.ladder_tables(STATISTICS)
    values = report_numbers.further_macros(ladders)
    earlier = {**report_numbers.macros(ladders, report_numbers.run_tables(STATISTICS)),
               **report_numbers.confirmation_macros(report_numbers.sample_tables(STATISTICS))}
    assert not set(values) & set(earlier) and all(re.fullmatch(r"[A-Za-z]+", name) for name in values)
    # single seeds and their spread, two error rates, the ladder difference and its two rates, architecture groups, counts
    assert len(values) == 48 + 16 + 2 * 128 + 3 * 64 + 320 + 15 + 10 + 5

    aurocs = pd.read_csv(STATISTICS / "open-images-500k-input" / "aurocs.csv")
    seeds = aurocs[(aurocs.test_set == "commfor_eval") & (aurocs.model == "pico") & (aurocs.condition == "clean")].iloc[0].per_seed.split()
    assert [values[f"AurocSeedOiEvalPico{name}"] for name in ["Zero", "One", "Two"]] == [f"{float(v):.3f}" for v in seeds]
    assert values["AurocSeedSpreadOiEvalPico"] == f"{max(map(float, seeds)) - min(map(float, seeds)):.3f}"
    for ladder in report_numbers.LADDERS.values():  # the seed macros name no order: clean is the same in both
        clean = [pd.read_csv(STATISTICS / f"{ladder}-{order}" / "aurocs.csv").query("condition == 'clean'").per_seed.tolist()
                 for order in ["input", "platform"]]
        assert clean[0] == clean[1]

    rates = pd.read_csv(STATISTICS / "plain-500k-platform" / "error_rates.csv")
    row = rates[(rates.test_set == "openfake") & (rates.model == "nano") & (rates.condition == "social")].iloc[0]
    assert values["FprPlainPlatformOpenFakeNanoSocial"] == f"{100 * row.fpr:.0f}"
    assert values["FnrPlainPlatformOpenFakeNanoSocial"] == f"{100 * row.fnr:.0f}"

    difference = pd.read_csv(STATISTICS / "open-images-500k-input" / "ladder_difference.csv")
    row = difference[(difference.test_set == "openfake") & (difference.model == "pico") & (difference.condition == "clean")].iloc[0]
    assert row.estimate < 0 and values["OiMinusPlainInputOpenFakePicoClean"] == f"\\ensuremath{{-}}{-row.estimate:.3f}"
    assert values["FprOiMinusPlainInputOpenFakePicoClean"] == f"\\ensuremath{{-}}{-100 * row.fpr_minus:.0f}"
    assert values["FnrOiMinusPlainInputOpenFakePicoClean"] == f"{100 * row.fnr_minus:.0f}"
    cells = difference[difference.test_set.isin(["commfor_eval", "openfake"])]
    counted = [int(values[f"OiMinusPlainInput{name}"]) for name in ["Higher", "Lower", "NoDifference", "Open"]]
    assert sum(counted) == int(values["OiMinusPlainInputCells"]) == len(cells) == 32
    assert counted[1] == int(((cells.outcome == "difference") & (cells.estimate < 0)).sum())

    groups = pd.read_csv(STATISTICS / "open-images-500k-input" / "by_architecture.csv")
    row = groups[(groups.architecture == "GAN") & (groups.model == "base") & (groups.condition == "jpeg50")].iloc[0]
    assert values["ArchitectureOiInputGanBaseJpegFifty"] == f"{row.auroc:.3f}" and values["ArchitectureGeneratorsGan"] == str(row.n_generators)
    assert sum(int(values[f"ArchitectureGenerators{name}"]) for name in report_numbers.ARCHITECTURES) == 21


def test_drop_counts_add_up_and_split_by_sign():
    ladders = report_numbers.ladder_tables(STATISTICS)
    values = report_numbers.further_macros(ladders)
    names = ["LosesMore", "LosesLess", "NoDifference", "Open"]
    for ladder in ["Oi", "Plain"]:
        rows = ladders[(ladder, "Input")]["drop_difference"]
        rows = rows[(rows.against == "base") & rows.test_set.isin(["commfor_eval", "openfake"])]
        assert int(values[f"DropVsBase{ladder}Comparisons"]) == len(rows) == 18
        assert int(values[f"DropVsBase{ladder}LosesMore"]) == int(((rows.outcome == "difference") & (rows.estimate > 0)).sum())
        assert sum(int(values[f"DropVsBase{ladder}{name}"]) for name in names) == 18
    for name in names + ["Comparisons"]:
        assert int(values[f"DropVsBaseBoth{name}"]) == int(values[f"DropVsBaseOi{name}"]) + int(values[f"DropVsBasePlain{name}"])


def test_outcome_counts_on_a_made_up_table():
    rows = pd.DataFrame({"outcome": ["difference", "difference", "difference", "open", "no meaningful difference"],
                         "estimate": [0.05, -0.03, 0.04, 0.01, 0.0]})
    assert report_numbers.outcome_counts(rows, "Up", "Down") == {"": "5", "Up": "2", "Down": "1", "NoDifference": "1", "Open": "1"}


def test_the_two_new_tables():
    ladders = report_numbers.ladder_tables(STATISTICS)
    text = report_numbers.ladder_difference_tex(ladders)
    row = report_numbers.one(ladders[("Oi", "Input")]["ladder_difference"], test_set="commfor_eval", model="pico", condition="clean")
    assert row.outcome == "open" and f"Pico & {report_numbers.number(row.estimate)}$^{{\\circ}}$" in text
    assert text.count("\\\\") == 1 + 2 * (1 + 4)  # the header, then two blocks of a title and four models
    text = report_numbers.by_architecture_tex(ladders)
    gan = report_numbers.one(ladders[("Oi", "Input")]["by_architecture"], architecture="GAN", model="base", condition="clean")
    assert "GAN & 2 & " in text and f"& {gan.auroc:.3f} \\\\" in text
    assert text.count("\\\\") == 1 + 2 * (1 + 5)


def test_same_family_and_error_rate_change_tables():
    ladders = report_numbers.ladder_tables(STATISTICS)
    text = report_numbers.same_family_tex(ladders)
    novelty = ladders[("Oi", "Input")]["novelty"]
    novelty = novelty[novelty.fakes == "same_family"]
    assert len(novelty) == 32 and set(novelty.minus_fakes) == {"absent"}
    assert "Eval: 4 same-family, 17 absent" in text and "OpenFake: 1 same-family, 19 absent" in text
    row = report_numbers.one(novelty, test_set="openfake", model="pico", condition="jpeg50")
    assert row.outcome == "open" and f"{report_numbers.number(row.estimate)}$^{{\\circ}}$" in text
    assert text.count("$^{\\ast}$") == int((novelty.outcome == "difference").sum()) == 31
    assert text.count("\\\\") == 1 + 2 * (1 + 4)  # the header, then two blocks of a title and four models
    # the text's "all 16 cells" on Eval
    assert (novelty[novelty.test_set == "commfor_eval"].outcome == "difference").all()

    text = report_numbers.error_rate_change_tex(ladders)
    difference = ladders[("Oi", "Input")]["ladder_difference"]
    clean = difference[(difference.condition == "clean") & difference.test_set.isin(["commfor_eval", "openfake"])]
    assert len(clean) == 8 and (clean.fpr_minus < 0).all() and (clean.fnr_minus > 0).all()  # "a drop every time", "a rise every time"
    base = report_numbers.one(clean, test_set="openfake", model="base")
    assert f"& {report_numbers.percent(base.fpr_minus)} & {report_numbers.percent(base.fnr_minus)} \\\\" in text
    assert text.count("\\\\") == 2 + 4  # two header rows, then four models
