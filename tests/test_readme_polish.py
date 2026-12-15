"""Acceptance check for the README polish (lead-written; builders must not edit)."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
READMES = ["README.md", "README.zh-CN.md"]
ORDER = ["why", "install", "quick start", "10-minute recipe", "how it works", "when to use", "feature map", "docs",
         "development", "license"]


def body(name):
    return (ROOT / name).read_text(encoding="utf-8")


def h2(text):
    text = re.sub(r"^```.*?^```", "", text, flags=re.S | re.M)
    return re.findall(r"^## (.+)$", text, flags=re.M)


def numbers(headings):
    return [m.group(1) for h in headings if (m := re.search(r"\b(\d\d) ·", h))]


def test_english_sections_in_order():
    heads = [h.lower() for h in h2(body("README.md"))]
    positions = []
    for key in ORDER:
        found = [i for i, h in enumerate(heads) if key in h]
        assert len(found) == 1, key
        positions.append(found[0])
    assert positions == sorted(positions) and len(heads) == len(ORDER)


@pytest.mark.parametrize("name", READMES)
def test_numbered_sections_run_01_to_07(name):
    assert numbers(h2(body(name))) == [f"{i:02d}" for i in range(1, 8)]


def test_chinese_readme_has_the_same_sections():
    assert len(h2(body("README.zh-CN.md"))) == len(h2(body("README.md")))


@pytest.mark.parametrize("name", READMES)
def test_tidy(name):
    text = body(name)
    assert len(text.splitlines()) <= 290
    assert "> [!" not in text  # GitHub alerts render as literal text on PyPI
    assert "Upgrading from 0.3" not in text and "v0.4.0" not in text


@pytest.mark.parametrize("name", READMES)
def test_header_nav_reaches_every_numbered_section(name):
    text = body(name)
    header = text.split("</div>", 1)[0]
    page = "" if name == "README.md" else "/blob/main/README.zh-CN.md"
    nav = set(re.findall(rf'href="https://github\.com/CountZero-Error/Featranker{re.escape(page)}#([^"]+)"', header))
    numbered = [h for h in h2(text) if re.search(r"\b\d\d ·", h)]
    assert len(nav & {slug(h) for h in numbered}) >= 5


def slug(heading):
    heading = re.sub(r"<[^>]+>", "", heading).strip().lower()
    heading = re.sub(r"[^\w\- ]", "", heading)
    return heading.replace(" ", "-")


def test_pypi_renders_the_readme():
    pytest.importorskip("comrak")  # readme_renderer >= 44 markdown backend
    renderer = pytest.importorskip("readme_renderer.markdown")
    html = renderer.render(body("README.md"))
    assert html and "[!" not in html and "featranker-banner.svg" in html and "consensus.png" in html
