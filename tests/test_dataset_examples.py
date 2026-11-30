"""Acceptance check for the real-data classification examples (lead-written; builders must not edit)."""
import contextlib
import io
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs"
# (page, dataset loader, strings the example must contain)
EXAMPLES = [
    ("getting-started.md", "load_breast_cancer", ['task="clf"', 'scoring="roc_auc"', "feature_groups="]),
    ("guide/noise-and-evidence.md", "load_breast_cancer", ['task="clf"', "evidence=True", '["correlation"]']),
    ("guide/models-and-scoring.md", "load_wine", ['task="clf"']),
]
PAIR = re.compile(r"^```python\n(.*?)^```\s*\n```text\n(.*?)^```", flags=re.S | re.M)


def example(page, loader):
    found = [(code, shown) for code, shown in PAIR.findall((DOCS / page).read_text(encoding="utf-8"))
             if loader in code]
    assert len(found) == 1, f"{page}: expected one {loader} example with shown output"
    return found[0]


def ids(case):
    return f"{case[0]}:{case[1]}"


@pytest.mark.parametrize("case", EXAMPLES, ids=ids)
def test_example_is_self_contained_and_complete(case):
    page, loader, needed = case
    code, _ = example(page, loader)
    assert re.search(rf"^from sklearn\.datasets import .*\b{loader}\b", code, flags=re.M)
    assert re.search(r"^from featranker import", code, flags=re.M)
    assert not [s for s in needed if s not in code]


@pytest.mark.parametrize("case", EXAMPLES, ids=ids)
def test_shown_output_is_what_the_example_prints(case, tmp_path, monkeypatch):
    page, loader, _ = case
    code, shown = example(page, loader)
    monkeypatch.chdir(tmp_path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, page, "exec"), {"__name__": "__main__"})
    printed = [line.rstrip() for line in out.getvalue().strip("\n").splitlines()]
    assert printed == [line.rstrip() for line in shown.strip("\n").splitlines()]


@pytest.mark.parametrize("case", EXAMPLES, ids=ids)
def test_chinese_page_has_the_same_example(case):
    page, loader, _ = case
    code, shown = example(page, loader)
    zh = (DOCS / "zh-CN" / page).read_text(encoding="utf-8")
    assert f"```python\n{code}```" in zh and f"```text\n{shown}```" in zh

