"""Acceptance check for the dossier README (owner picked draft A, 2026-12-01; lead-written, builders must not edit)."""
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
ASSETS = ROOT / "docs" / "assets"
BANNER = ASSETS / "featranker-banner.svg"
CHAPTERS = ASSETS / "chapters"
SCRIPT = ASSETS / "make_readme_art.py"
RAW = "https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/"
READMES = [ROOT / "README.md", ROOT / "README.zh-CN.md"]
SVG_MAX_BYTES = 60_000
UNSAFE = ("<script", "@import", "@font-face", "foreignObject", "href=", "url(http", "<image")


def text(path):
    return path.read_text(encoding="utf-8")


def version():
    return re.search(r'^version = "([^"]+)"', text(ROOT / "pyproject.toml"), flags=re.M).group(1)


def art():
    return [BANNER] + sorted(CHAPTERS.glob("*.svg"))


def test_art_is_safe_small_svg():
    assert len(art()) > 1
    for path in art():
        svg = text(path)
        ET.fromstring(svg)
        assert len(svg.encode()) <= SVG_MAX_BYTES, path.name
        assert not [u for u in UNSAFE if u in svg], path.name
        assert not re.search(r"\son\w+=", svg), f"{path.name} has an event handler"


def test_banner_is_the_dossier():
    svg = text(BANNER)
    colours = {c.lower() for c in re.findall(r"#([0-9A-Fa-f]{6})\b", svg)}
    assert {"a8281e", "f0a535", "e8e3d3", "1c1b17"} <= colours, "band, phosphor, paper, ink"
    assert f"revision {version()}" in svg.lower(), "banner revision follows pyproject"
    assert re.search(r'<svg[^>]*role="img"[^>]*aria-label="[^"]*FEATRANKER', svg)


def test_art_is_generated_and_in_sync(tmp_path):
    subprocess.run([sys.executable, str(SCRIPT), str(tmp_path)], check=True, cwd=ROOT)
    made = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.svg"))
    have = sorted(p.relative_to(ASSETS).as_posix() for p in art())
    assert made == have
    for name in made:
        assert (tmp_path / name).read_bytes() == (ASSETS / name).read_bytes(), f"{name} is stale; rerun {SCRIPT.name}"


@pytest.mark.parametrize("path", READMES, ids=lambda p: p.name)
def test_banner_alt_carries_the_pixel_text(path):
    tag = re.search(r'<img src="' + re.escape(RAW) + r'featranker-banner\.svg"[^>]*>', text(path))
    assert tag, "banner loads from main by absolute URL (PyPI needs it)"
    alt = re.search(r'alt="([^"]*)"', tag.group(0)).group(1)
    assert "FEATRANKER" in alt and version() in alt


@pytest.mark.parametrize("path", READMES, ids=lambda p: p.name)
def test_every_section_has_a_chapter_tag(path):
    lines = text(path).splitlines()
    heads = [i for i, line in enumerate(lines) if line.startswith("## ")]
    assert heads
    for i in heads:
        before = [line for line in lines[:i] if line.strip()][-1]
        tag = re.fullmatch(r'<img src="' + re.escape(RAW) + r'(chapters/[\w.-]+\.svg)" alt="" width="100%">', before)
        assert tag, f"no chapter tag before {lines[i]!r}"
        assert (ASSETS / tag.group(1)).exists(), tag.group(1)


def test_chinese_tags_carry_no_english_words():
    for name in re.findall(r"chapters/([\w.-]+\.svg)", text(ROOT / "README.zh-CN.md")):
        assert name.startswith("zh-"), name
