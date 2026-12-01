"""Acceptance check for the cli-fixes change (lead-written; builders must not edit)."""
import re
import sys
from pathlib import Path

import pytest

import featranker.cli as cli_module

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize(
    "given, written",
    [
        ("report", "report.json"),
        ("run.v1", "run.v1.json"),
        ("results.2026-12-01", "results.2026-12-01.json"),
        ("report.json", "report.json"),
        ("r.JSON", "r.JSON"),
    ],
)
def test_output_appends_json_and_keeps_dots(given, written):
    assert cli_module._output_file(Path("out") / given) == Path("out") / written


def test_dotted_output_is_written_under_its_full_name(tmp_path, monkeypatch):
    for name, rows in (("train.csv", 30), ("eval.csv", 20)):
        lines = ["signal,noise,target"]
        lines += [f"{i},{(i * 7) % 5},{2 * i + 1}" for i in range(rows)]
        (tmp_path / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "featranker", "--task", "reg", "--group", "linear",
        "--train-data", str(tmp_path / "train.csv"),
        "--eval-data", str(tmp_path / "eval.csv"),
        "--target", "target", "--scoring", "r2", "--n-repeats", "2",
        "--random-state", "0", "--quiet", "--output", str(tmp_path / "run.v1"),
    ])
    assert cli_module.main() == 0
    assert (tmp_path / "run.v1.json").is_file()
    assert not (tmp_path / "run.json").exists()


def test_auto_categorical_skips_the_weight_column(tmp_path, monkeypatch, capsys):
    rows = ["city,x,w,target", "a,1,1,0", "b,2,NA,1", "a,3,1,0", "b,4,1,1"]
    for name in ("train.csv", "eval.csv"):
        (tmp_path / name).write_text("\n".join(rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "featranker", "--task", "clf",
        "--train-data", str(tmp_path / "train.csv"),
        "--eval-data", str(tmp_path / "eval.csv"),
        "--target", "target", "--scoring", "accuracy",
        "--sample-weight", "w", "--categorical", "auto",
    ])
    with pytest.raises(SystemExit):
        cli_module.main()
    err = capsys.readouterr().err
    assert "weight values must be numeric" in err
    assert "--categorical" not in err.split("error:", 1)[-1]


def test_ci_core_matrix_tests_python_311():
    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    matrix = re.search(r'python-version: \[([^\]]*)\]', workflow).group(1)
    assert '"3.11"' in matrix and '"3.10"' in matrix
