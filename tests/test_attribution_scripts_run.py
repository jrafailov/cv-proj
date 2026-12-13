"""The attribution scripts import on this code, and `--help` prints the usage and writes nothing.

A script whose functions take tables or arrays has its own test file. This one covers the rest.
"""

import importlib
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from helpers import encoded, opened, picture, pixels

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
WITH_OPTIONS = ["attribution_table"]
# This one reads no arguments, so `--help` would start the run. It is imported only.
WITHOUT_OPTIONS = ["rebuild_mixed_history"]


@pytest.mark.parametrize("name", WITH_OPTIONS + WITHOUT_OPTIONS)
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


def test_mixed_history_decodes_an_original_and_adds_no_jpeg_pass():
    import rebuild_mixed_history

    raw = encoded(picture(0), "PNG")
    assert np.array_equal(pixels(rebuild_mixed_history.decode_only(raw)), pixels(opened(raw)))
