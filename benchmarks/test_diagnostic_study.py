"""Controls for the final study. No OpenML or long fits in CI."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

import diagnostic_study as study
from featranker import Report


def example():
    fractions = {"a": 1., "b": 1., "c": 0., "d": 0., "e": 0.}
    vote = dict(feature_group="pair", family_above_shadow=fractions, above_shadow_share=.4)
    row = dict(feature_group="pair", above_shadow_share=.4, n_splits_ranked=5,
               family_above_shadow_share=fractions, shadow_families=2)
    splits = [dict(split=i, report=dict(baseline_score=.1, consensus=[vote])) for i in range(5)]
    return Report(evaluation_mode="resampled", feature_groups={"pair": ["x1", "x3"]},
                  n_splits=5, splits=splits, stability=[row], failures=[])


def test_use_only_live_finding_and_replay_every_group_member():
    report = example()
    result = study.decision(report, [2], 4)
    assert result["columns"] == dict(all=[0, 1, 2, 3], share=[2], plus=[1, 2, 3])
    assert result["flags"] == ["pair"] and not result["withheld"]
    assert result == study.decision(Report(result["evidence"]), [2], 4)
    report["splits"][1]["report"]["consensus"] = []
    silent = study.decision(report, [2], 4)
    assert silent["columns"]["plus"] == [2] and silent["flags"] == []
    assert silent["silent"] == [1] and silent["withheld"] == ["pair"]
    report = example()
    report["stability"][0]["shadow_families"] = 1
    ordinary = study.decision(report, [2], 4)
    assert not (ordinary["silent"] or ordinary["flags"] or ordinary["withheld"])


def test_single_training_ranking_and_paired_rows(monkeypatch):
    y = np.arange(100.)
    x = np.repeat(y[:, None], 4, axis=1)
    calls = []

    def fit(rows, target):
        assert np.array_equal(rows[:, 0], target)
        calls.append(("rank", tuple(target)))
        return SimpleNamespace(report_=example(), get_support=lambda indices: np.array([2]))

    def score(model, task, seed, train, target, test, held, cols, smoke):
        assert np.array_equal(train[:, 0], target)
        assert np.array_equal(test[:, 0], held)
        calls.append((model, tuple(target), tuple(held), len(cols)))
        return len(cols) / 4

    monkeypatch.setattr(study.run, "_consensus", lambda *a, **kw: SimpleNamespace(fit=fit))
    monkeypatch.setattr(study.nested, "score", score)
    result = study.evaluate(x, y, "reg", 2)
    a, b = train_test_split(y, test_size=.3, random_state=2)
    assert result["status"] == "ok"
    assert calls == [("rank", tuple(a))] + [
        (m, tuple(a), tuple(b), k) for m in study.run.MODELS for k in (4, 1, 3)
    ]


def test_failed_ranking_retains_only_all_and_failed_score_is_missing(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("no ranking")

    def score(model, *args):
        return float("nan") if model == "linear" else .75

    monkeypatch.setattr(study.run, "_consensus", fail)
    monkeypatch.setattr(study.nested, "score", score)
    result = study.evaluate(np.arange(200.).reshape(100, 2), np.arange(100.), "reg", 0)
    assert result["status"] == "error" and len(result["errors"]) == 2
    assert result["scores"]["linear"] == dict(all=None, share=None, plus=None)
    assert result["scores"]["hist_gb"] == dict(all=.75, share=None, plus=None)


def test_cannot_expand_empty_or_duplicate_pilot():
    with pytest.raises(ValueError, match="grid"):
        study.check([], pilot=True)
    with pytest.raises(ValueError, match="grid"):
        study.check([dict(dataset="letter", seed=0)] * 12, pilot=True)


def test_pair_bands_are_inclusive_and_missing_seed_is_not_averaged():
    from diagnostic_results import paired

    for delta, band in ((.01, "within"), (-.01, "within"), (.011, "better"), (-.011, "worse")):
        scores = [dict(plus=.5 + delta, share=.5)] * 3
        value, conclusion = paired(scores, "plus", "share")
        assert value == pytest.approx(delta) and conclusion == band
        assert paired(scores[:2], "plus", "share") == (None, "incomplete")
        scores[-1] = dict(plus=None, share=.5)
        assert paired(scores, "plus", "share") == (None, "incomplete")


def test_empty_selection_is_labeled_and_identical_masks_share_scores(monkeypatch):
    raw = example()
    raw["splits"][1]["report"]["consensus"] = []
    fitted = SimpleNamespace(report_=raw, get_support=lambda indices: np.array([], dtype=int))
    monkeypatch.setattr(study.run, "_consensus", lambda *a, **kw: SimpleNamespace(fit=lambda x, y: fitted))
    calls = []

    def dummy(*args):
        calls.append(1)
        return .25

    monkeypatch.setattr(study.run, "_dummy_score", dummy)
    monkeypatch.setattr(study.nested, "score", lambda *a: .8)
    result = study.evaluate(np.arange(400.).reshape(100, 4), np.arange(100.), "reg", 0)
    assert result["dummy"] == ["share", "plus"] and result["status"] == "ok"
    assert len(calls) == len(study.run.MODELS)
    assert all(s == dict(all=.8, share=.25, plus=.25) for s in result["scores"].values())


def test_replay_published_evidence_offline(monkeypatch):
    from diagnostic_results import replay

    def forbidden(*args, **kwargs):
        pytest.fail("Replay must neither load data nor fit a model")

    monkeypatch.setattr(study.run, "load", forbidden)
    monkeypatch.setattr(study.run, "_consensus", forbidden)
    monkeypatch.setattr(study.nested, "score", forbidden)
    root = study.SPLITS.parent
    data = json.loads((root / "full.json").read_text())
    assert data["metadata"]["package"]["source_sha256"] == study.SOURCE
    summary = replay(data["runs"])
    assert summary == json.loads((root / "summary.json").read_text())
    assert summary["runs"] == 39 and summary["scores"] == 351
    assert all(sum(counts.values()) == 39 for counts in summary["counts"].values())


@pytest.mark.parametrize("edit", [
    lambda row: row.update(test_sha256="unverified"),
    lambda row: row["columns"]["plus"].append(-1),
    lambda row: row["columns"]["share"].clear(),
    lambda row: row["scores"]["linear"].update(share=None),
    lambda row: row["scores"]["hist_gb"].update(all=-20.),
    lambda row: row.update(flags=["not_in_report"]),
])
def test_invalid_pilot_cannot_unlock_the_remaining_datasets(edit):
    rows = json.loads((study.SPLITS.parent / "full.json").read_text())["runs"][:12]
    edit(rows[0])
    with pytest.raises(ValueError):
        study.check(rows, pilot=True)
