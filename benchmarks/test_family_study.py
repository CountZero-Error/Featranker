import json

import numpy as np
import pytest

import family_results as results
import family_study as study


def test_fixed_jobs_match_archive_and_use_fresh_seeds():
    old = json.loads(study.ARCHIVE.read_text())["runs"]
    keys = ("study", "task", "group", "mode", "seed")
    replay = study.synthetic_jobs("replay")
    assert len(replay) == 240
    assert set(replay) == {tuple(r[k] for k in keys) for r in old}
    new = study.synthetic_jobs("synthetic")
    assert len(new) == len(set(new)) == 1440
    assert {j[-1] for j in new} == set(range(200, 230))


def test_generators_preserve_roles_and_realize_the_fixed_designs():
    standard, hard, xor, correlated, additive, null = (
        study.generate(design, "reg", 201) for design in study.DESIGNS
    )
    assert np.array_equal(standard.X, hard.X) and np.array_equal(xor.X, additive.X)
    a, b, c, d, e = (standard.X[:, standard.names.index(n)] for n in standard.roles["signal"])
    main = 2 * a + 3 * (b > 0) + 1.5 * e
    np.testing.assert_allclose(2 * standard.y - hard.y, main + 2 * c * d)
    np.testing.assert_allclose(xor.y - additive.y,
                               np.where(c * d < 0, 2, -2) - np.sqrt(2) * (c + d))
    proxy = correlated.roles["neutral"][1]
    assert proxy not in correlated.roles["noise"]
    assert np.corrcoef(c, correlated.X[:, correlated.names.index(proxy)])[0, 1] == pytest.approx(.9, abs=.02)
    assert np.array_equal(correlated.y, standard.y)
    assert null.roles["noise"] == null.names
    for design in study.DESIGNS:
        clf = study.generate(design, "clf", 201)
        assert set(clf.y) == {0, 1}
        assert np.array_equal(clf.X, study.generate(design, "reg", 201).X)


def test_no_consensus_counts_as_empty_and_failures_survive(monkeypatch):
    splits = [{"split": i, "report": {"consensus": [], "baseline_score": .5}} for i in range(10)]
    report = dict(splits=splits, failures=[], stability=[])
    calls = []

    def rank(*args):
        calls.append(args)
        return report

    monkeypatch.setattr(study.cal, "featranker_report", rank)
    job = ("signal", "clf", "fast", "joint", 200)
    row = study.synthetic(job)
    assert len(calls) == 1 and row["empty_splits"] == 10
    assert row["selected"] == {k: [] for k in study.cal.RULES}
    assert row["evidence"]["splits"] == splits
    splits.pop()
    assert study.synthetic(job)["status"] == "error"


def test_resume_requires_matching_inputs(tmp_path):
    study.execute("pilot", tmp_path, [], None, 1, {"a": 1})
    with pytest.raises(ValueError, match="inputs changed"):
        study.execute("pilot", tmp_path, [], None, 1, {"a": 2})


def test_thresholds_use_joint_recovery_and_all_null_inputs():
    def cell(design, selections):
        roles = study.generate(design, "clf", 200).roles
        rows = [dict(status="ok", failures=[], empty_splits=0 if names else 10, ungated=0,
                     seconds=3., roles=roles,
                     selected={k: names if k == "fam2" else [] for k in study.cal.RULES})
                for names in selections]
        return results.cell(rows)

    c, d = study.generate("signal", "clf", 200).roles["signal"][2:4]
    good = cell("signal", [[c, d]] * 27 + [[c], [d], []])
    null = cell("null", [["f0"]] * 15 + [[]] * 15)
    assert null["no_consensus"] == 15 and null["noise_inputs"] == 300
    assert good["rules"]["added"]["both"] == 27
    assert good["rules"]["union"]["by_role"] == {"c": 28, "d": 28}
    assert results.primary_passes(good, null)
    assert not results.primary_passes(cell("signal", [[c, d]] * 26 + [[c], [d]] * 2), null)
    assert not results.primary_passes(good, cell("null", [["f0"]] * 16 + [[]] * 14))
    assert not results.primary_passes(good, {**null, "errors": 1})
    assert not results.primary_passes(good, {**null, "runs": 29})


def test_real_deltas_require_three_matched_pairs_and_use_inclusive_band():
    rows = [dict(dataset=name, seed=seed, status="ok",
                 columns=dict(all=[0, 1], share=[0], fam2=[1], union=[0, 1]),
                 scores={model: dict(all=.8, share=.79, fam2=.82, union=.75)
                         for model in results.run.MODELS})
            for name in results.families.DATA for seed in range(3)]
    rows[0]["scores"]["linear"]["share"] = None
    summary = results.real_summary(rows)
    assert summary["missing"] == 1 and summary["changed_masks"] == summary["added"] == 39
    assert summary["counts"]["share-all"] == dict(within=38, incomplete=1, better=0, worse=0)
    assert summary["counts"]["fam2-all"]["better"] == 39
    assert summary["counts"]["union-share"]["worse"] == 38
    with pytest.raises(ValueError, match="duplicated"):
        results.real_summary(rows[1:] + rows[-1:])


def test_replay_compares_membership_without_using_rank_order():
    original = json.loads(study.ARCHIVE.read_text())["runs"][0]
    original["selected"]["fam2"].reverse()
    assert results.replay_differences([original]) == []
    original["selected"]["fam2"].pop()
    assert results.replay_differences([original])[0]["rules"] == ["fam2"]


def test_saved_evidence_reproduces_decisions_and_summary_flags():
    root = study.ARCHIVE.parent / "families-20261214"
    replay, synthetic, real = [
        json.loads((root / f"{stage}.json").read_text())["runs"]
        for stage in ("replay", "synthetic", "real")
    ]
    saved = json.loads((root / "summary.json").read_text())
    timing = saved.pop("timing")
    assert results.summarize(replay, synthetic, real) == saved
    assert saved["primary_passes"] and not saved["replay_differences"]
    assert saved["real"]["missing"] == saved["real"]["errors"] == 0
    assert saved["real"]["counts"]["union-share"] == dict(better=17, worse=1, within=21, incomplete=0)
    assert len(timing["timings"]) == 30 and 0 < timing["median_fraction"] <= .1
    for row in synthetic:
        if "evidence" not in row:
            continue
        report = dict(row["evidence"], n_splits=10, scoring="roc_auc")
        assert study.cal.apply_rules(report["stability"]) == row["selected"]
        finding = results.summary.summarize(report)[-1]
        assert finding["code"] == "family_disagreement"
        assert set(finding["evidence"]["groups"]) == set(row["selected"]["fam2"]) - set(row["selected"]["share"])
