"""Expected behavior on saved evidence, independent of any model fit."""

import copy
import json

import pytest

from featranker import Report, summarize


def report():
    groups = {"private_a": ["secret_1"], "private_b": ["secret_2"]}
    rows = []
    for group in groups:
        shares = {"forest": .75, "boosting": 1., "kernel": 0., "linear": 0.}
        rows.append(dict(feature_group=group, median_rank=1., n_splits_ranked=4,
                         above_shadow_share=.4375, shadow_families=2, family_above_shadow_share=shares))
    splits = []
    for i in range(4):
        consensus = []
        for group in groups:
            fractions = {"forest": float(i < 3), "boosting": 1., "kernel": 0., "linear": 0.}
            consensus.append(dict(feature_group=group, family_above_shadow=fractions,
                                  above_shadow_share=sum(fractions.values()) / 4))
        child = dict(baseline_score=0., consensus=consensus, feature_groups=groups,
                     models={k: dict(family=k, in_consensus=True) for k in fractions})
        splits.append(dict(split=i, report=child))
    return Report(evaluation_mode="resampled", n_splits=4, feature_groups=groups, splits=splits,
                  scoring="roc_auc", failures=[], stability=rows, schema_version=2)


def test_one_descriptive_finding_with_supporting_shares_and_no_side_effects():
    raw = report()
    before = copy.deepcopy(raw)
    public = raw.share_summary()
    findings = raw.summary()
    assert findings == summarize(json.loads(json.dumps(raw)))
    assert [f["code"] for f in findings] == ["below_shadow", "family_disagreement"]
    finding = findings[-1]
    assert (finding["severity"], finding["basis"], finding["scoring"]) == ("info", "descriptive", "roc_auc")
    assert finding["evidence"]["groups"] == {
        name: {"above_shadow_share": .4375, "family_above_shadow_share": {"forest": .75, "boosting": 1.}}
        for name in raw["feature_groups"]
    }
    assert all(word in finding["message"] for word in ("private_a", "forest", "boosting", "interaction"))
    json.dumps(findings, allow_nan=False)
    assert raw == before and raw.share_summary() == public
    assert all(word not in json.dumps(public) for word in ("private_a", "forest", "boosting", "secret_1"))


def test_one_half_is_excluded_on_both_sides():
    raw = report()
    raw["stability"][0]["above_shadow_share"] = .5
    raw["stability"][1]["family_above_shadow_share"]["forest"] = .5
    raw["stability"][1]["shadow_families"] = 1
    assert [f["code"] for f in raw.summary()] == ["below_shadow"]


@pytest.mark.parametrize("field,value", [
    ("above_shadow_share", .5), ("above_shadow_share", None), ("above_shadow_share", -1),
    ("shadow_families", 3), ("shadow_families", 2.), ("n_splits_ranked", 3),
    ("family_above_shadow_share", {"a": .5, "b": .75}), ("family_above_shadow_share", None),
    ("family_above_shadow_share", {"a": .7, "b": True}),
    ("family_above_shadow_share", {"a": .7, "b": 1.1}),
    ("family_above_shadow_share", {"a": .7, "b": .9, "c": float("nan")}),
])
def test_unreliable_rows_do_not_hide_valid_neighbors(field, value):
    raw = report()
    raw["stability"][0][field] = value
    finding = raw.summary()[-1]
    assert finding["code"] == "family_disagreement"
    assert list(finding["evidence"]["groups"]) == ["private_b"]


@pytest.mark.parametrize("edit", [
    lambda r: r["splits"].pop(),
    lambda r: r["splits"][0].update(split=1),
    lambda r: r["splits"][0]["report"].update(baseline_score=None),
    lambda r: r["splits"][0]["report"].update(consensus=[]),
    lambda r: r.update(shadows=False),
    lambda r: r.update(shadow_test={"min_p_value": .03125, "n_trials": 5}),
    lambda r: r["failures"].append(dict(stage="split", split=0)),
    lambda r: r.pop("n_splits"),
    lambda r: [row.pop("family_above_shadow_share") for row in r["stability"]],
])
def test_missing_or_incomplete_evidence_suppresses_diagnostic(edit):
    raw = report()
    edit(raw)
    assert "family_disagreement" not in {f["code"] for f in raw.summary()}
