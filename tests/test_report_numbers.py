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


def test_text_macros_are_counted_from_the_tables():
    ladders, runs, samples = (report_numbers.ladder_tables(STATISTICS), report_numbers.run_tables(STATISTICS),
                              report_numbers.sample_tables(STATISTICS))
    lr_check = pd.read_csv(STATISTICS.parent / "learning-rate-check" / "lr_check.csv")
    values = report_numbers.text_macros(ladders, runs, samples, lr_check)
    further = report_numbers.further_macros(ladders)
    earlier = {**report_numbers.macros(ladders, runs), **report_numbers.confirmation_macros(samples), **further}
    assert not set(values) & set(earlier) and all(re.fullmatch(r"[A-Za-z]+", name) for name in values)
    test_sets, small, damaged = ["commfor_eval", "openfake"], ["atto", "pico", "nano"], ["jpeg50", "downscale", "social"]

    # JPEG 50: a smaller model's drop minus Base's, counted here from the two ladders' files
    rows = pd.concat(pd.read_csv(STATISTICS / f"{ladder}-input" / "drop_difference.csv") for ladder in report_numbers.LADDERS.values())
    rows = rows[(rows.against == "base") & rows.test_set.isin(test_sets) & (rows.condition == "jpeg50")]
    assert int(values["DropVsBaseBothJpegFiftyComparisons"]) == len(rows) == 12
    assert int(values["DropVsBaseBothJpegFiftyBelow"]) == int((rows.estimate < 0).sum())
    assert int(values["DropVsBaseBothJpegFiftyLosesLess"]) == int(((rows.estimate < 0) & (rows.outcome == "difference")).sum())
    # every JPEG 50 difference on OpenFake is confirmed; on Eval on the Open Images ladder only Pico's is
    assert values["DropVsBaseBothJpegFiftyOpenFakeLosesLess"] == values["DropVsBaseBothJpegFiftyOpenFakeComparisons"] == "6"
    assert list(rows[(rows.ladder == "open-images-500k") & (rows.test_set == "commfor_eval") & (rows.outcome == "difference")].model) == ["pico"]
    assert set(rows[rows.outcome != "difference"].test_set) == {"commfor_eval"}
    assert float(earlier["OiMinusPlainInputEvalPicoClean"]) > 0  # Open Images raised all four models' clean AUROC on Eval
    for name in ["DropVsBaseBoth", "ConfirmDrop"]:  # the five counts of a condition fit together
        for c in report_numbers.DAMAGED:
            n = {count: int(values[f"{name}{c}{count}"]) for count in ["Comparisons", "Below", "Above", "LosesLess", "LosesMore", "NoDifference", "Open"]}
            assert n["Below"] + n["Above"] <= n["Comparisons"] and n["LosesLess"] <= n["Below"] and n["LosesMore"] <= n["Above"]
            assert n["LosesLess"] + n["LosesMore"] + n["NoDifference"] + n["Open"] == n["Comparisons"]
    for count in ["LosesLess", "LosesMore"]:  # and the three conditions add up to the count over all of them
        assert sum(int(values[f"DropVsBaseBoth{c}{count}"]) for c in report_numbers.DAMAGED) == int(further[f"DropVsBaseBoth{count}"])
    assert int(values["ConfirmDropJpegFiftyComparisons"]) == 6
    # the confirmed JPEG 50 differences, split by test set, with their sizes read here from the same rows
    less = rows[(rows.estimate < 0) & (rows.outcome == "difference")]
    for s, test_set in report_numbers.TEST_SETS.items():
        sizes = -less[less.test_set == test_set].estimate
        assert values[f"DropVsBaseBothJpegFiftyLosesLess{s}"] == str(len(sizes))
        assert values[f"DropVsBaseBothJpegFiftyLosesLess{s}Min"] == f"{sizes.min():.3f}" and values[f"DropVsBaseBothJpegFiftyLosesLess{s}Max"] == f"{sizes.max():.3f}"
    assert sum(int(values[f"DropVsBaseBothJpegFiftyLosesLess{s}"]) for s in report_numbers.TEST_SETS) == int(values["DropVsBaseBothJpegFiftyLosesLess"])
    for c in report_numbers.DAMAGED:  # the two test sets of a condition add up to the condition
        for count in ["Comparisons", "Below", "Above", "LosesLess", "LosesMore", "NoDifference", "Open"]:
            assert sum(int(values[f"DropVsBaseBoth{c}{s}{count}"]) for s in report_numbers.TEST_SETS) == int(values[f"DropVsBaseBoth{c}{count}"])
    assert values["DropVsBaseBothSocialOpenFakeBelow"] == values["DropVsBaseBothSocialOpenFakeComparisons"] == "6"  # the text's "6 of 6"
    # platform order, counted from its own files
    platform = pd.concat(pd.read_csv(STATISTICS / f"{ladder}-platform" / "drop_difference.csv") for ladder in report_numbers.LADDERS.values())
    platform = platform[(platform.against == "base") & platform.test_set.isin(test_sets) & (platform.condition == "jpeg50")]
    assert int(values["DropVsBasePlatformBothJpegFiftyBelow"]) == int((platform.estimate < 0).sum())
    assert int(values["DropVsBasePlatformBothJpegFiftyLosesLess"]) == int(((platform.estimate < 0) & (platform.outcome == "difference")).sum())

    # under damage Base keeps the higher seed mean everywhere but one cell of the Open Images ladder
    aurocs = pd.read_csv(STATISTICS / "open-images-500k-input" / "aurocs.csv")
    mean = aurocs.set_index(["test_set", "model", "condition"]).auroc
    not_ahead = [(t, m, c) for t in test_sets for m in small for c in damaged if mean[(t, "base", c)] <= mean[(t, m, c)]]
    assert not_ahead == [("openfake", "atto", "jpeg50")]
    assert values["DamagedComparisonsOi"] == "18" and values["DamagedBaseAheadOi"] == "17"
    # JPEG 50 drop as a share of the clean AUROC above 0.5, and social against JPEG 50, recounted here
    share_below = 0
    for ladder in report_numbers.LADDERS.values():
        m = pd.read_csv(STATISTICS / f"{ladder}-input" / "aurocs.csv").set_index(["test_set", "model", "condition"]).auroc
        for t in test_sets:
            share = {model: (m[(t, model, "clean")] - m[(t, model, "jpeg50")]) / (m[(t, model, "clean")] - 0.5) for model in small + ["base"]}
            share_below += sum(share[model] < share["base"] for model in small)
    assert int(values["DropShareVsBaseBothJpegFiftyBelow"]) == share_below <= int(values["DropShareVsBaseBothJpegFiftyComparisons"]) == 12
    not_below = [(t, model) for t in test_sets for model in small + ["base"] if mean[(t, model, "social")] >= mean[(t, model, "jpeg50")]]
    assert not_below == [("commfor_eval", "base")] and values["SocialBelowJpegFiftyOi"] == "7" and values["SocialBelowJpegFiftyCellsOi"] == "8"
    # on the plain ladder the cells where Base is not ahead include JPEG 50 on OpenFake against all three smaller models
    plain = pd.read_csv(STATISTICS / "plain-500k-input" / "aurocs.csv").set_index(["test_set", "model", "condition"]).auroc
    not_ahead = [(t, m, c) for t in test_sets for m in small for c in damaged if plain[(t, "base", c)] <= plain[(t, m, c)]]
    assert set(not_ahead) == {("openfake", m, "jpeg50") for m in small} | {("openfake", "atto", "social")}
    assert values["DamagedBaseAheadPlain"] == str(18 - len(not_ahead))
    assert f"{plain[('openfake', 'base', 'social')]:.3f}" == f"{plain[('openfake', 'atto', 'social')]:.3f}"  # "level with Atto"
    # each smaller model trails Base on a test set by less than it loses between the practice split and that test set
    for t in test_sets:
        for m in small:
            assert mean[(t, "base", "clean")] - mean[(t, m, "clean")] < mean[("practice", m, "clean")] - mean[(t, m, "clean")]

    # the lowest practice run is Pico's seed 0, as the text says
    practice = aurocs[(aurocs.test_set == "practice") & (aurocs.condition == "clean")]
    lowest = min((float(v), row.model, seed) for row in practice.itertuples() for seed, v in enumerate(row.per_seed.split()))
    assert lowest[1:] == ("pico", 0) and values["PracticeAurocSeedMinOi"] == f"{lowest[0]:.3f}"
    assert values["PracticeAurocMinOi"] == f"{practice.auroc.min():.3f}" and values["PracticeAurocMaxOi"] == f"{practice.auroc.max():.3f}"
    # on the practice split Base loses the least under JPEG 50, as the text says
    practice_drop = {model: mean[("practice", model, "clean")] - mean[("practice", model, "jpeg50")] for model in small + ["base"]}
    assert min(practice_drop, key=practice_drop.get) == "base"
    assert int(values["NoveltyDifferencesOiInputEval"]) == int(values["NoveltyCellsOiInputEval"]) == 16  # the text's "all 16 cells"

    # platform order under JPEG 50, counted here from the two ladders' files: half of the smaller models' cells keep the clean AUROC
    kept = {}
    for ladder in report_numbers.LADDERS.values():
        mean = pd.read_csv(STATISTICS / f"{ladder}-platform" / "aurocs.csv").set_index(["test_set", "model", "condition"]).auroc
        kept.update({(ladder, t, m): mean[(t, m, "jpeg50")] >= mean[(t, m, "clean")] for t in test_sets for m in small + ["base"]})
    assert values["PlatformJpegFiftySmallKept"] == str(sum(v for cell, v in kept.items() if cell[2] != "base")) == "6"
    assert values["PlatformJpegFiftySmallCells"] == "12"
    assert values["PlatformJpegFiftyBaseFell"] == values["PlatformJpegFiftyBaseCells"] == "4"  # the text's "all 4 of its cases"
    assert not any(v for cell, v in kept.items() if cell[2] == "base")

    # no run of either ladder is under the 0.90 practice line of the rerun rule, so the rule was never used
    for ladder in report_numbers.LADDERS.values():
        on_practice = pd.read_csv(STATISTICS / f"{ladder}-input" / "aurocs.csv")
        on_practice = on_practice[(on_practice.test_set == "practice") & (on_practice.condition == "clean")]
        assert len(on_practice) == 4 and min(float(v) for seeds in on_practice.per_seed for v in seeds.split()) >= 0.90

    # the two sets of distillation runs
    key = ["test_set", "model", "condition"]
    record = pd.read_csv(STATISTICS / "distillation-record-input" / "gain.csv").set_index(key)
    repeat = pd.read_csv(STATISTICS / "distillation-input" / "gain.csv").set_index(key).loc[record.index]
    on_tests = record.index.get_level_values("test_set").isin(test_sets)
    assert values["GainMoveMax"] == f"{(record.estimate - repeat.estimate).abs()[on_tests].max():.3f}"
    # the gain under damage minus the clean gain: its largest move, from its own tables and again from the gains
    over = [pd.read_csv(STATISTICS / name / "gain_damaged_minus_clean.csv").set_index(key).estimate
            for name in ["distillation-record-input", "distillation-input"]]
    for s, test_set in report_numbers.TEST_SETS.items():
        on_one = over[0].index.get_level_values("test_set") == test_set
        assert values[f"GainOverCleanMoveMax{s}"] == f"{(over[0] - over[1].loc[over[0].index]).abs()[on_one].max():.3f}"
        from_gains = max(abs((record.estimate[(test_set, m, c)] - record.estimate[(test_set, m, "clean")])
                             - (repeat.estimate[(test_set, m, c)] - repeat.estimate[(test_set, m, "clean")]))
                         for m in ["atto", "pico"] for c in damaged)
        assert abs(float(values[f"GainOverCleanMoveMax{s}"]) - from_gains) < 0.0011  # the files round to four places
        # and each confirmed JPEG 50 difference on that test set is larger than it, which is why the text sets them side by side
        assert float(values[f"DropVsBaseBothJpegFiftyLosesLess{s}Min"]) > float(values[f"GainOverCleanMoveMax{s}"])
    # on OpenFake the clean loss is most of the gain over clean for Atto and under half of it for Pico, in both sets, as the text says
    for gains in [record.estimate, repeat.estimate]:
        loss = {model: -gains[("openfake", model, "clean")] for model in ["atto", "pico"]}
        assert all(loss["atto"] > 0.5 * (gains[("openfake", "atto", c)] + loss["atto"]) for c in ["jpeg50", "social"])
        assert 0 < loss["pico"] < 0.5 * (gains[("openfake", "pico", "social")] + loss["pico"])
    changed = (record.outcome != repeat.outcome)[on_tests]
    assert int(values["GainOutcomeChangesAtto"]) == int(changed.xs("atto", level="model").sum()) == 0
    assert int(values["GainOutcomeChangesPico"]) == int(changed.xs("pico", level="model").sum())
    assert values["GainCellsAtto"] == values["GainCellsPico"] == "8"

    # the learning-rate check: its Base at 5e-5 is the plain ladder's Base, and it leads the three smaller models
    clean = lr_check[(lr_check.order == "input") & (lr_check.condition == "clean")].set_index(["test_set", "model"]).auroc_5e5
    for s, test_set in report_numbers.TEST_SETS.items():
        assert values[f"LrCheck{s}Base"] == earlier[f"AurocPlainInput{s}BaseClean"]
        assert values[f"LrCheck{s}Max"] == f"{max(clean[(test_set, model)] for model in small):.3f}"
        assert values[f"LrCheck{s}Min"] == f"{min(clean[(test_set, model)] for model in small):.3f}"
        assert float(values[f"LrCheck{s}LeadMin"]) > 0.02
    assert int(values["LrCheckJpegFiftyBelow"]) <= int(values["LrCheckJpegFiftyComparisons"]) == 6


def test_sign_counts_on_a_made_up_table():
    rows = pd.DataFrame({"outcome": ["difference", "open", "difference", "no meaningful difference"],
                         "estimate": [-0.05, -0.01, 0.04, 0.0]})
    assert report_numbers.sign_counts(rows) == {"Comparisons": "4", "Below": "2", "Above": "1", "LosesLess": "1", "LosesMore": "1",
                                                "NoDifference": "1", "Open": "1"}


def test_source_macros_agree_with_the_error_rates_table():
    errors = pd.read_csv(STATISTICS.parent / "errors_by_group_open_images.csv")
    values = report_numbers.source_macros(errors)
    assert all(re.fullmatch(r"[A-Za-z]+", name) for name in values)
    rows = errors[(errors.test_set == "commfor_eval") & (errors.condition == "clean") & (errors.kind == "real_source")]
    assert set(rows.group) == {"LAION", "RAISE", "coco", "ffhq", "imagenet"}
    # the sources add up to the rate over every real, which aigi.stats computed from the scores on its own
    atto = rows[rows.run_id.str.contains("-atto-")]
    by_seed = atto.groupby("run_id").apply(lambda run: (run.fpr * run.n).sum() / run.n.sum(), include_groups=False)
    whole = pd.read_csv(STATISTICS / "open-images-500k-input" / "error_rates.csv")
    whole = whole[(whole.test_set == "commfor_eval") & (whole.model == "atto") & (whole.condition == "clean")].iloc[0]
    assert by_seed.mean() == pytest.approx(whole.fpr, abs=5e-4)
    laion = atto[atto.group == "LAION"]
    assert int(values["FprEvalLaionMin"]) <= round(100 * laion.fpr.mean()) <= int(values["FprEvalLaionMax"])
    assert values["RealShareEvalLaion"] == f"{100 * laion.n.iloc[0] / atto[atto.run_id == atto.run_id.iloc[0]].n.sum():.0f}"
    assert int(values["RealShareEvalLaion"]) < int(values["FpShareEvalLaionMin"]) <= int(values["FpShareEvalLaionMax"]) <= 100
    assert int(values["FprEvalOtherMax"]) < int(values["FprEvalImagenetMin"]) <= int(values["FprEvalImagenetMax"]) < int(values["FprEvalLaionMin"])


def test_retrain_macros_count_the_cells_inside_the_widened_range(tmp_path):
    values = report_numbers.retrain_macros(STATISTICS.parent)
    # the one input-order value outside the widened range is OpenFake under JPEG 50, as Appendix B says
    run = pd.read_csv(STATISTICS.parent / "f3_input_order.csv").set_index(["test_set", "condition"]).auroc
    seeds = pd.read_csv(STATISTICS.parent / "50k_atto_input_order.csv").groupby(["test_set", "condition"]).auroc
    outside = run[(run < seeds.min().loc[run.index] - 0.01) | (run > seeds.max().loc[run.index] + 0.01)]
    assert list(outside.index) == [("openfake", "jpeg50")]
    assert values["RetrainInputCells"] == "12" and values["RetrainPlatformCells"] == "8"  # practice has no damaged platform crops
    assert int(values["RetrainInputInside"]) <= 12 and values["RetrainPlatformInside"] == "8" and values["RetrainPlatformMissMax"] == "0.0000"
    # one cell is outside on a made-up pair of tables: 0.50 against seeds from 0.52 to 0.54 misses the widened range by 0.01
    columns = ["test_set", "condition", "auroc"]
    for order in ["input", "platform"]:
        pd.DataFrame([["openfake", "clean", 0.50], ["openfake", "jpeg50", 0.53]], columns=columns).to_csv(tmp_path / f"f3_{order}_order.csv", index=False)
        seeds = [["openfake", condition, auroc] for condition in ["clean", "jpeg50"] for auroc in [0.52, 0.53, 0.54]]
        pd.DataFrame(seeds, columns=columns).to_csv(tmp_path / f"50k_atto_{order}_order.csv", index=False)
    made_up = report_numbers.retrain_macros(tmp_path)
    assert made_up["RetrainInputCells"] == "2" and made_up["RetrainInputInside"] == "1" and made_up["RetrainInputMissMax"] == "0.0100"
