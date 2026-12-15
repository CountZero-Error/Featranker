"""Acceptance check for the readme-render-coverage change (lead-written; builders must not edit)."""
from pathlib import Path

import pytest
from readme_renderer import markdown

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("name", ["README.md", "README.zh-CN.md"])
def test_pypi_renders_readme_with_any_backend(name):
    # readme_renderer 44 renders with cmarkgfm, newer releases with comrak; the [test] extra installs the right one.
    html = markdown.render((ROOT / name).read_text(encoding="utf-8"), variant="GFM")
    assert html, "No Markdown backend: install the [test] extra (readme-renderer[md])"
    assert "featranker-banner.svg" in html and "consensus.png" in html
