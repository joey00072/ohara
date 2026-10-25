"""Every example entrypoint must import and print --help without side effects."""

import importlib.util
import runpy
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SCRIPTS = sorted(EXAMPLES.glob("*.py"))


def test_examples_are_discovered():
    assert len(SCRIPTS) > 10


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_example_help(script, monkeypatch, capsys):
    if script.stem == "benchmark_qwen38" and importlib.util.find_spec("triton") is None:
        pytest.skip("benchmark_qwen38 imports triton")
    # ab_status imports train_status from its own directory, as `python script.py` allows.
    monkeypatch.syspath_prepend(str(EXAMPLES))
    monkeypatch.setattr(sys, "argv", [str(script), "--help"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(script), run_name="__main__")
    assert exit_info.value.code == 0
    assert "usage:" in capsys.readouterr().out
