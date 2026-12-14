"""The downstream comparison must never rank, fit or scale on held-out rows."""

import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold

from examples import compare_family_groups as recipe


def sample():
    y = np.arange(60) % 2
    return np.repeat(np.arange(60)[:, None], 4, axis=1), y


class SavedReport(dict):
    def summary(self):
        return [{"code": "below_shadow", "evidence": {"groups": {"x3": .2}}},
                {"code": "family_disagreement", "evidence": {"groups": {"pair": {}}}}]


def test_one_training_ranking_then_paired_scores_with_groups(monkeypatch):
    x, y = sample()
    groups = {"pair": ["x1", "x2"]}
    calls = []

    def fit(self, X, target):
        calls.append(("rank", tuple(X[:, 0])))
        assert self.feature_groups == groups and np.array_equal(target, X[:, 0] % 2)
        assert (self.group, self.min_shadow_share, self.shadow_mode, self.cv, self.n_repeats) == (
            "fast", .5, "joint", 3, 3)
        self.support_ = np.array([True, False, False, False])
        self.n_features_in_ = 4
        self.report_ = SavedReport(feature_groups=groups, failures=[], n_splits=3,
                                   splits=[{"report": {"consensus": [1]}}] * 3)
        return self

    def score(model, train, target, test, heldout):
        assert np.array_equal(target, train[:, 0] % 2)
        assert np.array_equal(heldout, test[:, 0] % 2)
        calls.append(("score", tuple(train[:, 0]), tuple(test[:, 0]), train.shape[1]))
        return train.shape[1] / 4

    monkeypatch.setattr(recipe.ConsensusSelector, "fit", fit)
    monkeypatch.setattr(recipe, "score", score)
    rows = recipe.compare(x, y, feature_groups=groups)
    assert len(rows) == 3
    for row, (train, test) in zip(rows, StratifiedKFold(3, shuffle=True, random_state=0).split(x, y)):
        assert not row["failures"]
        assert calls.pop(0) == ("rank", tuple(train))
        assert row["columns"] == {"all": [0, 1, 2, 3], "share": [0], "plus": [0, 1, 2]}
        assert row["flagged"] == ["pair"]
        assert set(row["scores"]) == {"logistic", "histogram"}
        assert sorted(calls[:6]) == [
            ("score", tuple(train), tuple(test), width) for width in (1, 1, 3, 3, 4, 4)
        ]
        del calls[:6]
        for values in row["scores"].values():
            assert values == dict(all=1., share=.25, plus=.75)
    assert not calls


@pytest.mark.parametrize("failure", ["empty", "rank", "model"])
def test_incomplete_arms_keep_the_reference_and_omit_unpaired_means(monkeypatch, capsys, failure):
    def subsets(*args):
        if failure == "rank":
            raise ValueError("bad\nranking")
        return ([] if failure == "empty" else [0]), [0, 1], ["x1"]

    def score(model, train, *args):
        if failure == "model" and train.shape[1] == 2:
            raise ValueError("bad\nscore")
        return .75

    monkeypatch.setattr(recipe, "subsets", subsets)
    monkeypatch.setattr(recipe, "score", score)
    rows = recipe.compare(*sample())
    for row in rows:
        assert row["failures"]
        for scores in row["scores"].values():
            assert scores["all"] == .75
            assert scores["plus" if failure == "model" else "share"] is None
    recipe.show(rows)
    out, err = capsys.readouterr()
    assert "incomplete" in out and "mean added" not in out
    assert all(line.startswith(("[*] ", "[+] ", "[-] ")) for line in out.splitlines())
    assert err and all(line.startswith("[!] ") for line in err.splitlines())


def test_no_flags_means_no_extra_features(monkeypatch):
    monkeypatch.setattr(recipe, "subsets", lambda *args: ([0], [0], []))
    rows = recipe.compare(*sample())
    for row in rows:
        assert row["flagged"] == [] and not row["failures"]
        for scores in row["scores"].values():
            assert scores["plus"] == scores["share"]


def test_example_is_repeatable_and_uses_live_findings(capsys):
    x, y = recipe.load_breast_cancer(return_X_y=True)
    rows = recipe.compare(x, y)
    assert rows == recipe.compare(x, y)
    assert any(r["flagged"] for r in rows)
    assert all(not r["failures"] for r in rows)
    recipe.show(rows)
    out, err = capsys.readouterr()
    assert not err and out.count("mean added") == 2
    assert all(line.startswith(("[*] ", "[+] ")) for line in out.splitlines())
