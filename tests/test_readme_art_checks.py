"""Acceptance check for the readme-art-checks change (lead-written; builders must not edit)."""
import ast
import subprocess
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
ART = ROOT / "docs" / "assets" / "make_readme_art.py"


def test_generator_pins_lf_on_every_write():
    calls = [
        node for node in ast.walk(ast.parse(ART.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") in {"write_text", "open"}
    ]
    assert calls, "generator writes its files"
    for call in calls:
        newline = [kw.value for kw in call.keywords if kw.arg == "newline"]
        assert newline and isinstance(newline[0], ast.Constant) and newline[0].value == "\n"


def test_generated_svgs_have_no_cr(tmp_path):
    subprocess.run([sys.executable, str(ART), str(tmp_path)], check=True, capture_output=True)
    svgs = list(tmp_path.rglob("*.svg"))
    assert len(svgs) == 21
    assert not [p for p in svgs if b"\r" in p.read_bytes()]


@pytest.mark.parametrize("path", ["docs/assets/featranker-banner.svg", "docs/assets/chapters/01-install.svg"])
def test_git_checks_svgs_out_as_lf(path):
    out = subprocess.run(["git", "check-attr", "eol", "--", path], cwd=ROOT,
                         check=True, capture_output=True, text=True).stdout
    assert out.strip().endswith("eol: lf")


def test_test_extra_installs_the_pypi_renderer():
    line = re.search(r"^test = \[(.*)\]$", (ROOT / "pyproject.toml").read_text(encoding="utf-8"), flags=re.M)
    assert line and '"readme-renderer[md]' in line.group(1)


@pytest.mark.parametrize("name", ["README.md", "README.zh-CN.md"])
def test_pypi_renders_both_readmes(name):
    # readme_renderer >= 44 renders Markdown with comrak, not cmarkgfm; without it render() returns None.
    # The [test] extra installs it (checked above), so CI never skips this.
    pytest.importorskip("comrak")
    renderer = pytest.importorskip("readme_renderer.markdown")
    html = renderer.render((ROOT / name).read_text(encoding="utf-8"), variant="GFM")
    assert html and "featranker-banner.svg" in html and "consensus.png" in html
