"""Saved JSON is the public boundary for comparison and anonymous sharing."""

import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from featranker import FeatureRanker, Report, importance

X = np.random.default_rng(10).normal(size=(110, 4))
Y = X[:, 1] + 2 * X[:, 3]
NAMES = [f"CANARY-column-{i}" for i in range(4)]
MODEL = "CANARY-model"
FAMILY = "CANARY-family"


def make():
    return FeatureRanker("reg", models={MODEL: Ridge()}, families={MODEL: FAMILY}, verbose=False)


def rank(**kwargs):
    options = dict(scoring="r2", random_state=0, n_repeats=2)
    return make().fit(X[:70], Y[:70], NAMES).rank_features(X[70:], Y[70:], **{**options, **kwargs})


def folds(**kwargs):
    return make().rank_resampled(X, Y, scoring="r2", cv=3, n_repeats=1, random_state=1,
                                 feature_names=NAMES, **kwargs)


def copy_json(obj):
    return json.loads(json.dumps(obj, allow_nan=False))


def codes(result):
    return {issue["code"] for issue in result["issues"]}


@pytest.mark.parametrize("factory", [rank, folds])
def test_self_comparison_and_sharing_are_deterministic(factory):
    report = factory()
    raw = copy_json(report)
    before = deepcopy(raw)
    result = Report(raw).compare(report)
    assert result == report.compare(raw) == copy_json(result)
    assert result["status"] == "comparable" and not result["issues"]
    assert len(result["groups"]) == 4
    assert all(g["delta"] == 0 for g in result["groups"])
    assert report.share_summary() == Report(raw).share_summary()
    assert before == raw == report


def test_changed_rank_is_after_minus_before():
    old = rank()
    new = copy_json(old)
    new["consensus"][0]["median_rank"] += .5
    changed = [r for r in old.compare(new)["groups"] if r["delta"]]
    assert len(changed) == 1 and changed[0]["delta"] == .5


@pytest.mark.parametrize("key, code", [
    ("data_sha256", "data_changed"), ("train_data_sha256", "training_data_changed"),
    ("weights_sha256", "weights_changed"), ("train_weights_sha256", "training_weights_changed"),
    ("train_rows_sha256", "training_rows_changed"), ("shuffle_groups_sha256", "shuffle_groups_changed"),
    ("task", "task_changed"),
])
def test_data_and_weight_mismatches(key, code):
    old = rank()
    new = copy_json(old)
    new["run"][key] = "b" * 64
    result = old.compare(new)
    assert result["status"] == "incompatible" and code in codes(result)
    assert all(r["before_rank"] and r["after_rank"] and r["delta"] is None for r in result["groups"])


def test_actual_rows_not_just_seed_or_length():
    options = dict(max_samples=18, random_state=2)
    report = rank(**options)
    rows = np.sort(np.random.default_rng([2, 2]).choice(40, 18, replace=False))
    assert report["run"]["eval_rows_sha256"] == importance._labels_fingerprint(rows)
    assert report.compare(rank(**options))["status"] == "comparable"
    a, b = (rank(max_samples=18, random_state=None) for _ in range(2))
    assert a["run"]["data_sha256"] == b["run"]["data_sha256"]
    assert "evaluation_rows_changed" in codes(a.compare(b))
    legacy = copy_json(report)
    del legacy["run"]["eval_rows_sha256"]
    assert report.compare(legacy)["status"] == "unverified"


def test_group_and_voter_diagnostics():
    old = rank()
    new = copy_json(old)
    new["feature_groups"]["pair"] = [NAMES[0], NAMES[1]]
    for column in NAMES[:2]:
        del new["feature_groups"][column]
    new["consensus"] = [r for r in new["consensus"] if r["feature_group"] not in NAMES[:2]]
    new["consensus"].append({"feature_group": "pair", "median_rank": 2})
    new["models"]["replacement"] = new["models"].pop(MODEL)
    new["models"]["replacement"]["family"] = "other"
    result = old.compare(new)
    assert {"groups_changed", "voters_changed", "families_changed"} <= codes(result)
    assert result["before"]["voters"] == [MODEL]
    assert result["after"]["families"] == ["other"]
    assert {g["change"] for g in result["groups"]} == {"added", "removed", "same"}
    assert all(g["delta"] is None for g in result["groups"])
    new = copy_json(old)
    new["feature_groups"][NAMES[0]], new["feature_groups"][NAMES[1]] = [NAMES[1]], [NAMES[0]]
    assert sum(g["change"] == "regrouped" for g in old.compare(new)["groups"]) == 2


def test_comparison_refuses_false_confidence():
    old = rank()
    assert "scoring_changed" in codes(old.compare(rank(scoring="neg_mean_absolute_error")))
    custom = rank(scoring=lambda m, x, y: m.score(x, y))
    assert custom["run"]["scorer_origin"] == "callable"
    assert custom.compare(custom)["status"] == "unverified"
    legacy = copy_json(old)
    for key in ("run", "provenance", "schema_version"):
        del legacy[key]
    comp = old.compare(legacy)
    assert comp["status"] == "unverified" and all(g["delta"] is None for g in comp["groups"])
    assert "mode_changed" in codes(old.compare(folds()))
    new = copy_json(old)
    new["models"][MODEL]["params"]["alpha"] = 2.0
    assert "voter_settings_changed" in codes(old.compare(new))


def test_resampled_gate_failure_changed_sample_and_missing_split():
    old = folds(max_samples=12)
    new = copy_json(old)
    child = new["splits"][1]["report"]
    child["baseline_score"] = None
    child["run"]["eval_rows_sha256"] = "a" * 64
    child["failures"].append(dict(model="dummy", stage="ranking", message="dummy failed"))
    result = old.compare(new)
    assert {"gate_off", "evaluation_rows_changed", "model_failure"} <= codes(result)
    assert any(i.get("split") == 1 and i["code"] == "gate_off" for i in result["issues"])
    assert all(g["delta"] is None for g in result["groups"])
    new = copy_json(old)
    new["splits"].pop()
    assert "incomplete_splits" in codes(old.compare(new))
    new = copy_json(old)
    new["run"]["splits_sha256"] = "b" * 64
    assert "splits_changed" in codes(old.compare(new))


@pytest.mark.parametrize("factory, key", [(rank, "consensus"), (folds, "stability")])
def test_incomplete_primary_ranking_suppresses_all_deltas(factory, key):
    old = factory()
    new = copy_json(old)
    new[key].pop()
    result = old.compare(new)
    assert result["status"] == "unverified" and "incomplete_ranking" in codes(result)
    assert all(g["delta"] is None for g in result["groups"])


def test_shadow_seed_changes_the_augmented_input():
    old = rank()
    old.update(shadows=True, shadow_mode="independent", shadow_seed=11)
    result = old.compare({**old, "shadow_seed": 12})
    assert "settings_changed" in codes(result)
    assert all(g["delta"] is None for g in result["groups"])


@pytest.mark.parametrize("factory", [rank, folds])
def test_no_private_content_in_shareable_summary(factory):
    raw = factory()
    raw["scoring"] = "CANARY-scorer"
    raw["provenance"]["unknown"] = "/Users/CANARY"
    raw["failures"] = [dict(model=MODEL, stage="CANARY-stage", message="api_key=CANARY")]
    child = raw["splits"][0]["report"] if "splits" in raw else raw
    child["models"][MODEL]["params"]["api_key"] = "CANARY"
    child["models"][MODEL]["param_hashes"]["token"] = "CANARY-hash"
    child["failures"].append(dict(model=MODEL, stage="fit", message="/Users/CANARY"))
    raw["ablation"] = {"failures": child["failures"]}
    result = raw.share_summary()
    encoded = json.dumps(result, allow_nan=False)
    assert result["kind"] == "featranker_summary"
    assert "CANARY" not in encoded and "api_key" not in encoded
    assert raw["run"]["data_sha256"] not in encoded
    assert len(result["groups"]) == 4
    assert result["model_votes"][0]["family"] == "F1"
    assert len({x["group"] for x in result["groups"]}) == 4
    assert result == Report(copy_json(raw)).share_summary()
    with pytest.raises(ValueError, match="raw report"):
        raw.compare(result)
    with pytest.raises(ValueError, match="raw report"):
        make().fit(X[:70], Y[:70], NAMES).ablate(X[:70], Y[:70], X[70:], Y[70:], result)


def test_builtin_provenance_and_registry_identity():
    r = FeatureRanker("reg", group="fast", verbose=False).fit(X[:70], Y[:70], NAMES)
    report = r.rank_features(X[70:], Y[70:], scoring=["r2", "neg_mean_absolute_error"], n_repeats=1)
    assert report["run"]["registry_sha256"] == hashlib.sha256(importance.CONFIG_PATH.read_bytes()).hexdigest()
    assert report["run"]["scorer_origin"] == "sklearn"
    assert any(v.startswith("pandas==") for v in report["provenance"]["optional_packages"])
    assert rank()["run"]["registry_sha256"] is None
    new = copy_json(report)
    new["run"]["registry_sha256"] = "e" * 64
    assert "registry_changed" in codes(report.compare(new))


def test_malformed_report_cannot_emit_private_values_or_false_ranks():
    report = rank()
    with pytest.raises(TypeError):
        report.compare("report.json")
    report["consensus"][0]["median_rank"] = "secret-CANARY"
    with pytest.raises(ValueError, match="finite"):
        report.share_summary()
    repeated = folds()
    repeated["splits"][1]["split"] = 0
    with pytest.raises(ValueError, match="unique"):
        repeated.compare(repeated)


@pytest.mark.parametrize("key, value, code", [
    ("baseline_score", None, "gate_off"), ("consensus", [], "empty_consensus"),
    ("shuffle", "circular", "settings_changed"),
    ("provenance", {"featranker": "older"}, "environment_changed"),
])
def test_diagnostics_keep_both_ranks_if_available(key, value, code):
    old = rank()
    other = copy_json(old)
    other[key] = value
    result = old.compare(other)
    assert code in codes(result)
    assert all(g["before_rank"] is not None and g["delta"] is None for g in result["groups"])


def test_unknown_voter_settings_and_legacy_hashes():
    old = rank()
    other = copy_json(old)
    del other["models"][MODEL]["param_hashes"]
    other["run"]["fingerprint_scheme"] = 2
    other["run"]["train_max_samples"] = 40
    result = old.compare(other)
    assert result["status"] == "unverified"
    assert {"legacy_fingerprint", "training_rows_unknown", "voter_settings_unknown"} <= codes(result)


def test_per_split_voter_changes_are_visible_despite_matching_union():
    report = folds()
    current = copy_json(report)
    for r, i in ((report, 0), (current, 1)):
        child = r["splits"][i]["report"]
        child["models"]["second"] = child["models"].pop(MODEL)
    result = report.compare(current)
    assert result["before"]["voters"] == result["after"]["voters"]
    assert [i["split"] for i in result["issues"] if i["code"] == "voters_changed"] == [0, 1]
    assert result["status"] == "incompatible"
