"""Acceptance check for the cli-fixes-2 change (lead-written; builders must not edit)."""
from pathlib import Path

import pytest

import featranker.cli as cli_module

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize(
    "given, written",
    [
        (".json", ".json"),
        (".JSON", ".JSON"),
        ("run.v1", "run.v1.json"),
        ("report.txt", "report.txt.json"),
        ("report.json", "report.json"),
        (".hidden", ".hidden.json"),
    ],
)
def test_output_name_ending(given, written):
    assert cli_module._output_file(Path("out") / given) == Path("out") / written


def test_changelog_names_the_txt_break():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    newest = text.split("\n## ", 1)[1].split("\n## ", 1)[0]  # Unreleased, or the release that shipped it
    assert "report.txt.json" in newest
