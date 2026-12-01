"""Acceptance check for the amber-glyph README style (lead-written; builders must not edit)."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
READMES = [ROOT / "README.md", ROOT / "README.zh-CN.md"]
AMBER = "FFB000"


def text(path):
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("path", READMES, ids=lambda p: p.name)
def test_headings_use_glyphs(path):
    heads = re.findall(r"^## (.+)$", text(path), flags=re.M)
    assert heads
    for head in heads:
        expected = "◆ " if re.match(r"\S+ 0\d · ", head) else "⟡ "
        assert head.startswith(expected), head


@pytest.mark.parametrize("path", READMES, ids=lambda p: p.name)
def test_old_markers_are_gone(path):
    body = text(path)
    assert not [m for m in ("▍", "▣", "▼") if m in body]
    assert body.count("<h4>▸ ") == 6
    assert len(re.findall(r"^ ▸ ", body, flags=re.M)) == 6


@pytest.mark.parametrize("path", READMES, ids=lambda p: p.name)
def test_badges_are_amber(path):
    badges = re.findall(r'src="(https://img\.shields\.io/[^"]+)"', text(path))
    assert len(badges) == 4
    for url in badges:
        colours = re.findall(r"(?:color|logoColor)=([0-9A-Fa-f]{6})|-([0-9A-Fa-f]{6})\?", url)
        hexes = {c for pair in colours for c in pair if c}
        assert hexes == {AMBER}, url
        assert "labelColor=1C1B19" in url


def test_both_readmes_match_in_shape():
    en, zh = (re.findall(r"^## (\S)", text(p), flags=re.M) for p in READMES)
    assert en == zh
