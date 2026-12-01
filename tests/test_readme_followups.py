"""Acceptance check for the dossier review follow-ups (lead-written; builders must not edit)."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
ASSETS = ROOT / "docs" / "assets"
SCRIPT = ASSETS / "make_readme_art.py"
TAG = re.compile(r'<img src="[^"]*/(chapters/[\w.-]+\.svg)" alt="" width="100%">')


def text(path):
    return path.read_text(encoding="utf-8")


def label(svg_path):
    match = re.search(r'<svg[^>]*aria-label="([^"]*)"', text(svg_path))
    assert match, f"{svg_path.name} has no aria-label"
    return match.group(1)


def tags_and_heads(readme):
    lines = [line for line in text(readme).splitlines() if line.strip()]
    return [(TAG.fullmatch(lines[i - 1]).group(1), line[3:]) for i, line in enumerate(lines)
            if line.startswith("## ") and TAG.fullmatch(lines[i - 1])]


def test_english_tags_name_their_section():
    pairs = tags_and_heads(ROOT / "README.md")
    assert len(pairs) == 10
    for tag, head in pairs:
        name = head.split("·")[-1].strip(" ◆⟡").upper()
        assert name in label(ASSETS / tag), (tag, head)


def test_chinese_tags_carry_their_number_and_no_latin():
    pairs = tags_and_heads(ROOT / "README.zh-CN.md")
    assert len(pairs) == 10
    for tag, head in pairs:
        said = label(ASSETS / tag)
        assert not re.search(r"[A-Za-z]", said), (tag, said)
        number = re.search(r"\b(0\d)\b", head)
        assert said == (f"§ {number.group(1)}" if number else "◆"), (tag, said)


def test_missing_pyproject_gives_a_tagged_error(tmp_path):
    copy = tmp_path / "a" / "b" / SCRIPT.name
    copy.parent.mkdir(parents=True)
    shutil.copy(SCRIPT, copy)
    run = subprocess.run([sys.executable, str(copy), str(tmp_path / "out")], capture_output=True, text=True)
    assert run.returncode != 0
    assert run.stderr.startswith("[x] "), run.stderr
    assert "Traceback" not in run.stderr


def test_no_dead_gap_parameter():
    assert "gap=" not in text(SCRIPT)


def test_chinese_tagline_glosses_dummy_baseline():
    assert "哑基线（dummy baseline）" in text(ROOT / "README.zh-CN.md").split("\n## ", 1)[0]
