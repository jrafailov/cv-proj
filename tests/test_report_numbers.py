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
    architecture = report_numbers.architecture_macros(ladders)
    ladder_gap = report_numbers.ladder_gap_macros(STATISTICS)
    confirmation = report_numbers.confirmation_macros(report_numbers.sample_tables(STATISTICS))
    all_names = set(values) | set(architecture) | set(ladder_gap) | set(confirmation)
    assert len(all_names) == len(values) + len(architecture) + len(ladder_gap) + len(confirmation)  # no collisions
    assert all(re.fullmatch(r"[A-Za-z]+", name) for name in all_names)  # LaTeX allows no digit in a macro name
    assert len(confirmation) == 128 + 12 + 13  # AUROCs and size effects of two samples, then the agreement counts
    # AUROC 2 ladders x 2 orders x 2 sets x 4 models x 4 conditions, and so on down the docstring's list
    assert len(values) == 128 + 128 + 128 + 96 + 72 + 12 + 64 + 48 + 32 + 64 + 128  # +128 Fpr, +128 Fnr, +128 Novelty
    assert len(architecture) == 2 * 2 * 5 * 4 * 4  # ladders x orders x architectures x models x conditions
    assert len(ladder_gap) == 2 * 2 * 4 * 4 * 3  # orders x sets x models x conditions, x (estimate, fpr, fnr)

    novelty = pd.read_csv(STATISTICS / "open-images-500k-input" / "novelty.csv")
    row = novelty[(novelty.test_set == "commfor_eval") & (novelty.model == "atto") & (novelty.condition == "clean")
                   & (novelty.fakes == "same_family") & (novelty.minus_fakes == "absent")].iloc[0]
    assert values["NoveltyOiInputEvalAttoClean"] == f"{row.estimate:.3f}"

    rates = pd.read_csv(STATISTICS / "open-images-500k-input" / "error_rates.csv")
    row = rates[(rates.test_set == "commfor_eval") & (rates.model == "atto") & (rates.condition == "clean")].iloc[0]
    assert values["FprOiInputEvalAttoClean"] == f"{row.fpr:.3f}" and values["FnrOiInputEvalAttoClean"] == f"{row.fnr:.3f}"

    arch = pd.read_csv(STATISTICS / "open-images-500k-input" / "by_architecture.csv")
    row = arch[(arch.architecture == "GAN") & (arch.model == "atto") & (arch.condition == "clean")].iloc[0]
    assert architecture["ArchitectureOiInputGANAttoClean"] == f"{row.auroc:.3f}"

    gap = pd.read_csv(STATISTICS / "open-images-500k-input" / "ladder_difference.csv")
    row = gap[(gap.test_set == "commfor_eval") & (gap.model == "atto") & (gap.condition == "clean")].iloc[0]
    assert ladder_gap["OiMinusPlainInputEvalAttoClean"] == f"{row.estimate:.3f}"
    assert row.fpr_minus < 0 and ladder_gap["OiMinusPlainFprInputEvalAttoClean"] == f"\\ensuremath{{-}}{-row.fpr_minus:.3f}"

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

