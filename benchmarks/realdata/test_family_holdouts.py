"""Checks for the four matched feature sets on outer holdouts."""

import json

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from benchmarks.realdata import families as f


@pytest.mark.parametrize("task", ["clf", "reg"])
def test_masks_equal_independent_fits(task, monkeypatch):
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
    x = np.random.default_rng(14).normal(size=(120, 6))
    x[::10, 3] = np.nan
    y = (x[:, 0] > 0).astype(int) if task == "clf" else x[:, 0] + x[:, 2]
    masks = f.masks(x, y, task, 1, smoke=True)
    for name, rule in [("share", dict(min_shadow_share=.5)), ("fam2", dict(min_shadow_families=2))]:
        sel = f.run._consensus(task, 1, True, **rule).fit(x, y)
        assert masks[name] == sel.get_support(indices=True).tolist()
    assert masks["union"] == sorted(set(masks["share"] + masks["fam2"]))
    assert masks["all"] == list(range(6))


def test_only_one_ranking_and_no_test_rows_before_scoring(monkeypatch):
    y = np.arange(90, dtype=float)
    x = np.repeat(y[:, None], 3, axis=1)
    calls = []

    def masks(train, target, *args):
        calls.append(("rank", set(train[:, 0]), set(target)))
        return dict(all=[0, 1, 2], share=[0], fam2=[1], union=[0, 1])

    def score(model, task, seed, train, target, test, held_out, columns, smoke):
        calls.append((model, set(target), set(held_out)))
        return len(columns) + float(held_out.mean())

    monkeypatch.setattr(f, "masks", masks)
    monkeypatch.setattr(f.nested, "score", score)
    train, test = train_test_split(y, test_size=.3, random_state=2)
    result = f.evaluate(x, y, "reg", 2)
    assert calls == [("rank", set(train), set(train))] + [
        (m, set(train), set(test)) for m in f.run.MODELS for _ in range(4)
    ]
    y[test.astype(int)] += 100
    changed = f.evaluate(x, y, "reg", 2)
    assert result["columns"] == changed["columns"] and changed["scores"] != result["scores"]


def test_empty_mask_uses_dummy_and_missing_rank_preserves_all(monkeypatch):
    x = np.random.default_rng(1).normal(size=(100, 2))
    monkeypatch.setattr(f, "masks", lambda *a: dict(all=[0, 1], share=[], fam2=[0], union=[0]))
    monkeypatch.setattr(f.nested, "score", lambda *a: .7)
    result = f.evaluate(x, x[:, 0], "reg", 0)
    assert result["dummy"] == ["share"] and result["status"] == "ok"
    assert all(v["share"] <= 0 for v in result["scores"].values())

    def fail(*args):
        raise RuntimeError("failed")

    monkeypatch.setattr(f, "masks", fail)
    result = f.evaluate(x, x[:, 0], "reg", 0)
    assert result["status"] == "error" and "failed" in result["errors"][0]
    assert all(v == dict(all=.7, share=None, fam2=None, union=None) for v in result["scores"].values())


def test_expansion_requires_complete_paired_pilot_and_matching_width():
    old = json.loads(f.nested.ARCHIVE.read_text())["rows"]
    by_key = {(r["dataset"], r["seed"], r["model"], r["arm"]): r for r in old}
    rows = []
    for name, spec in f.DATA.items():
        if spec["data_id"] not in f.nested.PILOT:
            continue
        for seed in range(3):
            scores = {}
            for model in f.run.MODELS:
                full = by_key[name, seed, model, "all"]
                share = by_key[name, seed, model, "fr_share"]
                scores[model] = dict(all=f.run._effective(full), share=f.run._effective(share), fam2=0., union=0.)
            columns = dict(all=list(range(full["n_kept"])), share=list(range(share["n_kept"])),
                           fam2=[], union=list(range(share["n_kept"])))
            rows.append(dict(dataset=name, seed=seed, shape=[spec["rows"], spec["features"]],
                             scores=scores, columns=columns, status="ok", errors=[]))
    f.check_pilot(rows)
    with pytest.raises(ValueError):
        f.check_pilot(rows[:-1] + rows[:1])
    rows[0]["columns"]["share"].append(999)
    with pytest.raises(ValueError, match="differs"):
        f.check_pilot(rows)
    rows[0]["scores"]["linear"]["union"] = None
    with pytest.raises(ValueError, match="Incomplete"):
        f.check_pilot(rows)
