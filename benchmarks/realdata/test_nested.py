"""The pilot runs only after these checks and the lightweight recipe tests pass."""

import json

import numpy as np
import pytest
from sklearn.model_selection import KFold, train_test_split

from benchmarks.realdata import nested
from examples.compare_subsets import choose_k


@pytest.fixture(autouse=True)
def limit_test_workers(monkeypatch):
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")


def test_grid_rule_and_missing_pairs():
    assert nested.grid(11) == [1, 2, 3, 5, 6, 9]
    assert nested.grid(4) == [1, 2, 3]
    assert choose_k({1: [-.011]*3, 2: [-.01]*3, 3: [.025]*3}, .01) == 2
    assert choose_k({1: [-.011]*3, 2: [None, .5, .5]}, .01) is None


@pytest.mark.parametrize("task", ["clf", "reg"])
def test_cached_masks_match_independent_selector_fits(task):
    rng = np.random.default_rng(14)
    x = rng.normal(size=(100, 6))
    x[::10, 3] = np.nan
    y = (x[:, 0] > 0).astype(int) if task == "clf" else x[:, 0] + x[:, 2]
    ks = nested.grid(6)
    masks = nested.masks(x, y, task, 1, ks, smoke=True)
    for k in ks:
        selector = nested.run._consensus(task, 1, True, k=k).fit(x, y)
        assert masks[k] == selector.get_support(indices=True).tolist()


def test_tied_medians_use_the_requested_cutoff():
    # x1 has places 1, 2, 3. x0 has places 2, 2, 4. At k=1 only x1 has a hit.
    splits = []
    for order in ("1032", "2013", "3120"):
        order = ["x" + i for i in order]
        ranking = [dict(feature_group=g, median_rank=i, mean_rank=i) for i, g in enumerate(order, 1)]
        splits.append({"report": {"feature_groups": {n: [n] for n in order}, "consensus": ranking}})
    report = dict(splits=splits, n_splits=3)
    assert nested.columns(report, 1) == [1]
    assert nested.columns(report, 2) == [0, 1]


def test_shared_folds_and_outer_isolation(monkeypatch):
    calls = []
    def rank(x, y, task, seed, ks, smoke):
        calls.append(("rank", set(y)))
        return {k: list(range(k)) for k in ks}

    def evaluate(model, task, seed, train, y, test, target, columns, smoke):
        calls.append((model, set(y), set(target)))
        # One model keeps all, another needs two, the last one needs one.
        minimum = {"linear": 4, "random_forest": 2, "hist_gb": 1}[model]
        return float(len(columns) >= minimum) + float(target.mean())
    monkeypatch.setattr(nested, "masks", rank)
    monkeypatch.setattr(nested, "score", evaluate)
    y = np.arange(90, dtype=float)
    x = np.repeat(y[:, None], 4, axis=1)
    train, test = train_test_split(np.arange(len(y)), test_size=.3, random_state=2)
    first = nested.evaluate(x, y, "reg", 2)
    expected = []
    for a, b in KFold(3, shuffle=True, random_state=2).split(train):
        expected.append(("rank", set(train[a])))
        expected.extend((m, set(train[a]), set(train[b])) for m in nested.run.MODELS for _ in range(4))
    expected.append(("rank", set(train)))
    expected.extend((m, set(train), set(test)) for m in nested.run.MODELS
                    for _ in range(1 if m == "linear" else 2))
    assert calls == expected
    assert [r["k"] for r in first["rows"]] == [None, 2, 1]
    x[test] += 1e4
    y[test] += 1e4
    again = nested.evaluate(x, y, "reg", 2)
    for a, b in zip(first["rows"], again["rows"]):
        for key in ("inner_deltas", "k", "columns"):
            assert a[key] == b[key]
        assert a["full"] != b["full"]


def test_no_pair_is_silently_dropped(monkeypatch):
    def fail(*args):
        raise ValueError("failed ranking")
    monkeypatch.setattr(nested, "masks", fail)
    y = np.arange(60, dtype=float)
    result = nested.evaluate(np.column_stack([y, y % 2]), y, "reg", 1, smoke=True)
    assert len(result["failures"]) == 3
    assert all(r["k"] is None and r["delta"] == 0 for r in result["rows"])
    json.dumps(result, allow_nan=False)


def test_restart_refuses_changed_inputs_and_partial_pilot(tmp_path):
    path = tmp_path / "pilot.json"
    meta = {"study": "original"}
    nested.save(path, {"metadata": meta, "runs": []})
    assert nested.resume(path, meta) == []
    with pytest.raises(ValueError, match="metadata"):
        nested.resume(path, {"study": "other"})
    with pytest.raises(ValueError, match="incomplete"):
        nested.check_pilot([], {})


def test_reproducible_scores_match_direct_refits():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(90, 4))
    y = 3 * x[:, 1] + x[:, 0] + rng.normal(size=len(x)) * .3
    result = nested.evaluate(x, y, "reg", 2, smoke=True)
    assert not result["failures"]
    original = result["rows"]
    assert original == nested.evaluate(x, y, "reg", 2, smoke=True)["rows"]
    train, test = train_test_split(np.arange(len(y)), test_size=.3, random_state=2)
    for row in original:
        k = row["k"]
        if k is not None:
            fit = nested.run._consensus("reg", 2, True, k=k).fit(x[train], y[train])
            assert row["columns"] == fit.get_support(indices=True).tolist()
        for cols, name in [(row["columns"], "score"), (list(range(4)), "full")]:
            model = nested.run._downstream(row["model"], "reg", 2, 20)
            model.fit(x[train][:, cols], y[train])
            assert row[name] == pytest.approx(model.score(x[test][:, cols], y[test]))


def test_published_study_keeps_pilot_choices_and_paired_scores():
    archive = json.loads(nested.ARCHIVE.read_text())
    baseline = {(r["dataset"], r["seed"], r["model"], r["arm"]): r["test_score"]
                for r in archive["rows"]}
    pilot = json.loads(nested.ARCHIVE.with_name("nested-20261212-pilot.json").read_text())
    study = json.loads(nested.ARCHIVE.with_name("nested-20261212.json").read_text())
    nested.check_pilot(pilot["runs"], baseline)
    assert pilot["completed"] == study["pilot_completed"] < study["completed"]
    assert pilot["metadata"] == study["metadata"]
    assert study["metadata"]["source_sha256"] == archive["featranker"]["source_sha256"]
    assert all(unit in study["runs"] for unit in pilot["runs"])
    assert study["summary"] == nested.summarize(study["runs"], baseline)
    keys = []
    for unit in study["runs"]:
        assert not unit["failures"]
        for row in unit["rows"]:
            key = unit["dataset"], unit["seed"], row["model"]
            keys.append(key)
            grid = {int(k): v for k, v in row["inner_deltas"].items()}
            assert sorted(grid) == nested.grid(unit["width"])
            assert all(len(v) == 3 and None not in v for v in grid.values())
            assert row["k"] == choose_k(grid, .01)
            assert row["n_kept"] == len(set(row["columns"])) == (row["k"] or unit["width"])
            assert abs(row["full"] - baseline[(*key, "all")]) <= 1e-9
            assert row["delta"] == row["score"] - row["full"]
    assert len(keys) == 117 and set(keys) == {k[:3] for k in baseline}
