"""Guard the separation of selection, validation and outer testing in the example."""

import numpy as np
import pytest
from sklearn.model_selection import KFold

from examples import compare_subsets as recipe


def test_smallest_complete_candidate_within_mean_loss():
    assert recipe.choose_k({5: [0, 0], 3: [-0.03, 0.01], 1: [-0.011, -0.01]}, 0.01) == 3
    assert recipe.choose_k({1: [None, 0.9], 2: [-0.011, -0.01]}, 0.01) is None
    assert recipe.choose_k({2: [0, 0], 1: [0, 0]}, 0) == 1
    with pytest.raises(ValueError):
        recipe.choose_k({1: [0]}, -1)


def test_training_rows_are_nested_and_comparisons_paired(monkeypatch):
    y = np.arange(90, dtype=float)
    X = np.column_stack((y, y % 2, y % 3, y % 7))
    cv = KFold(3, shuffle=True, random_state=0)
    expected = []
    for train, test in cv.split(X):
        for a, b in cv.split(X[train]):
            expected.extend((k, set(train[a]), set(train[b])) for k in (None, 1, 2))
        expected.extend((k, set(train), set(test)) for k in (None, 1))

    events = []
    for cls in (recipe.ConsensusSelector, recipe.StandardScaler, recipe.Ridge):
        original = cls.fit

        def record(self, X, y, *args, fit=original, **kwargs):
            events.append((type(self), getattr(self, "k", None), set(y)))
            return fit(self, X, y, *args, **kwargs)

        monkeypatch.setattr(cls, "fit", record)

    def score(model, X, y):
        events.append(("score", None, set(y)))
        # The outer scores strongly favor keeping all features.
        return -1 if len(y) == 30 and X.shape[1] < 4 else 0

    monkeypatch.setattr(recipe, "get_scorer", lambda name: score)
    rows = recipe.compare(X, y, task="reg", ks=[1, 2], tolerance=0,
                          feature_groups={"signal": ["x0", "x1"]})
    assert [(r["groups"], r["columns"], r["delta"]) for r in rows] == [(1, 2, -1)] * 3
    for k, train, test in expected:
        if k is not None:
            assert events.pop(0) == (recipe.ConsensusSelector, k, train)
            for _ in range(3):
                for cls in (recipe.StandardScaler, recipe.Ridge):
                    kind, _, ids = events.pop(0)
                    assert kind is cls and ids < train
        assert events[:3] == [(recipe.StandardScaler, None, train), (recipe.Ridge, None, train),
                              ("score", None, test)]
        del events[:3]
    assert not events


def test_failed_candidate_falls_back_to_full(monkeypatch):
    def broken(*args):
        raise ValueError("no ranking")

    monkeypatch.setattr(recipe.ConsensusSelector, "fit", broken)
    y = np.arange(60, dtype=float)
    rows = recipe.compare(np.column_stack([y, y % 2]), y, task="reg", ks=[1], tolerance=1)
    for row in rows:
        assert row["k"] is None and row["delta"] == 0 and row["columns"] == 2
        assert len(row["failures"]) == 3 and "no ranking" in row["failures"][0]


@pytest.mark.parametrize("task", ["reg", "clf"])
def test_reproducible_choices_and_outer_pairs(task):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(90, 4))
    y = X[:, 0] if task == "reg" else (X[:, 0] > 0).astype(int)

    def run():
        rows = recipe.compare(X, y, task=task, ks=[1, 2], tolerance=0.05)
        for row in rows:
            assert not row["failures"] and row.pop("seconds") > 0
            assert row["delta"] == pytest.approx(row["selected"] - row["full"])
        return rows

    assert run() == run()


def test_console_reports_incomplete_pairs_and_multiline_errors(monkeypatch, capsys):
    rows = [dict(fold=0, k=1, groups=1, columns=None, inner_deltas={1: [0.1], 2: [None]},
                 delta=None, seconds=0.1, failures=["outer error\nmore detail"])]
    monkeypatch.setattr(recipe, "compare", lambda *args, **kwargs: rows)
    recipe.main()
    output = capsys.readouterr()
    assert output.out.count("mean omitted") == 2
    assert output.err.splitlines() == ["[!] outer error more detail"] * 2
