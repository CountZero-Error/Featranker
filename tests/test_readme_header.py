"""Acceptance check for the glyph-style README header (lead-written; builders must not edit)."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
READMES = [ROOT / "README.md", ROOT / "README.zh-CN.md"]
BANNER = ROOT / "docs" / "assets" / "featranker-banner.svg"
GLYPHS = "◆⟡▸"


def text(path):
    return path.read_text(encoding="utf-8")


def head(path):
    """Everything before the first H2."""
    return text(path).split("\n## ", 1)[0]


def test_banner_is_amber_glyph_style():
    svg = text(BANNER)
    ET.fromstring(svg)
    colours = {c.upper() for c in re.findall(r"#([0-9A-Fa-f]{6})\b", svg)}
    assert "33FF66" not in colours, "no terminal green"
    assert "FFB000" in colours
    for gone in ("TERMINAL", "&gt;", "check_", "url(#scan)"):
        assert gone not in svg, gone
    assert "FEATRANKER" in svg and "Feature ranking you can check" in svg
    assert any(g in svg for g in GLYPHS)
    assert 'viewBox="0 0 1200 300"' in svg


@pytest.mark.parametrize("path", READMES, ids=lambda p: p.name)
def test_no_duplicate_title_but_top_anchor_kept(path):
    top = head(path)
    assert not re.search(r"^# ", top, flags=re.M), "the banner is the title"
    assert '<a id="featranker"></a>' in top
    assert text(path).count("#featranker\"") == 1, "footer link still targets the top"


@pytest.mark.parametrize("path", READMES, ids=lambda p: p.name)
def test_tagline_is_light(path):
    top = head(path)
    assert "<b>" not in top.split("<p>", 1)[1].split("</p>", 1)[0], "tagline not bold"
    assert len(re.sub(r"<[^>]+>", "", top.split("<p>", 1)[1].split("</p>", 1)[0])) <= 110


@pytest.mark.parametrize("path", READMES, ids=lambda p: p.name)
def test_shadows_still_mentioned_before_first_section(path):
    intro = text(path).split("\n## ", 1)[0].split("</div>", 1)[1]
    assert re.search(r"shadow|影子", intro)


@pytest.mark.parametrize("path", READMES, ids=lambda p: p.name)
def test_badges_have_no_whitespace_between_links(path):
    block = next(p for p in re.findall(r"<p>(.*?)</p>", head(path), flags=re.S) if "img.shields.io" in p)
    assert block.count("img.shields.io") == 4
    assert not re.search(r"</a>\s+<a", block), "whitespace between badge links renders as underscores"
