"""scripts/check_data_section_numbers.py: the parts that need no data."""

import pytest

import check_data_section_numbers as check


@pytest.fixture(autouse=True)
def fresh_record(monkeypatch):
    monkeypatch.setattr(check, "ROWS", [])
    monkeypatch.setattr(check, "MACROS", {})


def test_help_runs(capsys):
    with pytest.raises(SystemExit) as stop:
        check.main(["--help"])
    assert stop.value.code == 0 and "Recompute every number" in capsys.readouterr().out


def test_check_compares_at_the_places_the_section_prints(capsys):
    check.check("a rounded number", 0.998, 0.99843, places=3, macro="MetaOrig")
    check.check("a count", 25000, 25000, macro="SmallReal")
    check.check("a number that moved", 0.562, 0.571, places=3)
    assert check.ROWS == [True, True, False]
    assert check.MACROS == {"MetaOrig": "0.998", "SmallReal": "25000"}
    assert "DIFFERS  a number that moved: section 0.562, recomputed 0.571" in capsys.readouterr().out


def test_every_macro_needs_a_check_and_every_check_a_macro(tmp_path, capsys):
    macros = tmp_path / "numbers_data.tex"
    macros.write_text("% a comment\n\\newcommand{\\SmallReal}{25,000}\n\\newcommand{\\MetaOrig}{0.997}\n\\newcommand{\\Unchecked}{7}\n")
    check.check("a count", 25000, 25000, macro="SmallReal")      # agrees with the file, commas apart
    check.check("a number", 0.998, 0.998, places=3, macro="MetaOrig")  # the file says 0.997
    check.check("a number with no macro in the file", 3, 3, macro="Missing")
    check.ROWS.clear()
    check.compare_macros(macros, quick=False)
    out = capsys.readouterr().out
    assert check.ROWS == [True, False, False, False]
    assert "OK       \\SmallReal" in out and "DIFFERS  \\MetaOrig: file 0.997, recomputed 0.998" in out
    assert "NO CHECK  \\Unchecked = 7" in out and "NO MACRO  a check is named Missing" in out


def test_a_quick_run_does_not_fail_macros_it_skipped(tmp_path, capsys):
    macros = tmp_path / "numbers_data.tex"
    macros.write_text("\\newcommand{\\ShrinkAuroc}{0.852}\n")
    check.compare_macros(macros, quick=True)
    assert check.ROWS == [] and "skipped  \\ShrinkAuroc = 0.852" in capsys.readouterr().out
