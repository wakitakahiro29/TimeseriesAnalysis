import importlib.util
from pathlib import Path

import tsmini

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "docstrings.py"


def load():
    spec = importlib.util.spec_from_file_location("docstrings", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_public_name_is_written(tmp_path):
    text = load().main(tmp_path / "docstring.md").read_text(encoding="utf-8")
    for name in tsmini.__all__:
        assert f"`{name}" in text, name
    assert "#### `fit(y: Increment, exposure: Exposure, weights: TS | None = None) -> TestResult`" in text
    assert "#### `names -> list`（property）" in text


def test_docstring_md_is_up_to_date():
    """docstring を変えたら、.venv/bin/python tsmini/scripts/docstrings.py で作り直す"""
    module = load()
    assert module.OUT.read_text(encoding="utf-8") == module.render(), "docstring.md が古い。scripts/docstrings.py を実行する"
