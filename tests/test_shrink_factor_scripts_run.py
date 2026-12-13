"""The shrink-factor scripts import on this code, and `--help` prints the usage and writes nothing.

A script whose functions take tables or arrays has its own test file. This one covers the rest.
"""

import importlib
import runpy
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
WITH_OPTIONS = ["shrink_factor_direct", "shrink_factor_fractional", "shrink_factor_saved_scores", "shrink_factor_variants"]


@pytest.mark.parametrize("name", WITH_OPTIONS)
def test_the_script_imports(name):
    module = importlib.import_module(name)
    assert module.__file__ == str(SCRIPTS / f"{name}.py")


@pytest.mark.parametrize("name", WITH_OPTIONS)
def test_help_prints_the_usage_and_writes_nothing(name, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [f"{name}.py", "--help"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(SCRIPTS / f"{name}.py"), run_name="__main__")
    assert stopped.value.code == 0
    assert f"usage: {name}.py" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []
