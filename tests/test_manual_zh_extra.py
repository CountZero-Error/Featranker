"""Acceptance check for the remaining zh-CN pages (lead-written; builders must not edit)."""
import os
import re
from collections import Counter
from pathlib import Path

import pytest
from test_manual_zh import BLOB, CJK, DOCS, RAW, ROOT, ZH, anchors, prose, read

PAGES = ["report.md", "models.md", "api.md", "benchmark.md", "calibration.md", "realdata.md", "usage.md"]
PAIRS = [(DOCS / p, ZH / p) for p in PAGES]
FENCE = re.compile(r"^```[^\n]*\n.*?^```", flags=re.S | re.M)


def ids(pair):
    return pair[1].name


def no_code(body):
    return FENCE.sub("", body)


def numbers(body):
    """Numbers in the page outside code, link targets and HTML tags."""
    body = re.sub(r"\]\([^)]*\)|<[^>]+>", "", no_code(body))
    return Counter(re.findall(r"\d+(?:\.\d+)*", body))


def targets(path):
    """(resolved file, anchor) for every relative or repo link on a page."""
    body = no_code(read(path))
    found = []
    for target in re.findall(r"\]\(([^)\s]+)\)", body) + re.findall(r'(?:href|src)="([^"]+)"', body):
        if target.startswith(BLOB):
            base, target = ROOT, target[len(BLOB):]
        elif target.startswith(RAW):
            base, target = DOCS / "assets", target[len(RAW):]
        elif target.startswith("https://github.com/CountZero-Error/Featranker#"):
            base, target = ROOT, "README.md#" + target.split("#", 1)[1]
        elif re.match(r"[a-z]+:", target):
            continue
        else:
            base = path.parent
        file, _, anchor = target.partition("#")
        found.append(((base / file).resolve() if file else path.resolve(), anchor, target))
    return found


@pytest.mark.parametrize("pair", PAIRS, ids=ids)
def test_page_exists_with_one_title(pair):
    body = no_code(read(pair[1]))
    assert len([line for line in body.splitlines() if line.startswith("# ")]) == 1


@pytest.mark.parametrize("pair", PAIRS, ids=ids)
def test_code_blocks_are_identical(pair):
    assert FENCE.findall(read(pair[1])) == FENCE.findall(read(pair[0]))


@pytest.mark.parametrize("pair", PAIRS, ids=ids)
def test_numbers_are_kept(pair):
    english, chinese = numbers(read(pair[0])), numbers(read(pair[1]))
    assert english - chinese == Counter(), "numbers missing from the Chinese page"
    assert chinese - english == Counter(), "numbers added to the Chinese page"


@pytest.mark.parametrize("pair", PAIRS, ids=ids)
def test_prose_is_translated(pair):
    text = prose(read(pair[1]))
    letters = re.findall(r"[A-Za-z一-鿿]", text)
    assert letters and len(CJK.findall(text)) / len(letters) > 0.25


@pytest.mark.parametrize("pair", PAIRS, ids=ids)
def test_language_switch_both_ways(pair):
    english, chinese = pair
    forward = Path(os.path.relpath(chinese, english.parent)).as_posix()
    back = Path(os.path.relpath(english, chinese.parent)).as_posix()
    en_body, zh_body = read(english), read(chinese)
    assert f"]({forward})" in en_body and "简体中文" in en_body
    assert f"]({back})" in zh_body and "English" in zh_body


def chinese_pages():
    return sorted(ZH.rglob("*.md")) + [ROOT / "README.zh-CN.md"]


def test_links_resolve():
    broken = []
    for path in [p for pair in PAIRS for p in pair] + chinese_pages():
        for resolved, anchor, target in targets(path):
            if not resolved.exists() or (anchor and resolved.suffix == ".md" and anchor not in anchors(resolved)):
                broken.append((path.relative_to(ROOT).as_posix(), target))
    assert not broken


def test_chinese_pages_link_to_chinese_pages():
    english = {(DOCS / p).resolve(): (ZH / p).resolve() for p in PAGES}
    stray = []
    for path in chinese_pages():
        for resolved, _, target in targets(path):
            if resolved in english and english[resolved] != path.resolve():
                stray.append((path.relative_to(ROOT).as_posix(), target))
    assert not stray
