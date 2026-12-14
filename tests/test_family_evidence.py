"""Integrity checks for the saved split evidence behind a disagreement."""

import math

import pytest

from test_family_disagreement import report


def flagged(raw):
    return next((set(f["evidence"]["groups"]) for f in raw.summary()
                 if f["code"] == "family_disagreement"), set())


@pytest.mark.parametrize("edit", [
    lambda rows, row: rows.pop(0),
    lambda rows, row: rows.append(rows[0]),
    lambda rows, row: rows[0].pop("family_above_shadow"),
    lambda rows, row: rows[0].update(above_shadow_share=.25),
    lambda rows, row: rows[0]["family_above_shadow"].update(forest=float("nan")),
    lambda rows, row: rows[0]["family_above_shadow"].update(forest=True),
    lambda rows, row: row.update(above_shadow_share=.4),
    lambda rows, row: row.update(split_ranks=[1, 1, None, 1]),
    lambda rows, row: row["family_above_shadow_share"].update(forest=.625),
    lambda rows, row: row["family_above_shadow_share"].update(unseen=0.),
])
def test_inconsistent_group_only_suppresses_its_own_finding(edit):
    raw = report()
    edit(raw["splits"][0]["report"]["consensus"], raw["stability"][0])
    assert flagged(raw) == {"private_b"}


def test_duplicate_stability_row_cannot_give_two_votes():
    raw = report()
    raw["stability"].append(raw["stability"][0].copy())
    assert flagged(raw) == {"private_b"}


def test_missing_family_in_one_split_counts_as_zero():
    raw = report()
    vote = raw["splits"][-1]["report"]["consensus"][0]
    del vote["family_above_shadow"]["forest"]
    vote["above_shadow_share"] = 1 / 3
    row = raw["stability"][0]
    row["above_shadow_share"] = (3 * .5 + 1 / 3) / 4
    assert flagged(raw) == {"private_a", "private_b"}
    row["family_above_shadow_share"]["forest"] = 1.
    assert flagged(raw) == {"private_b"}


def test_unreliable_children_are_skipped_even_if_top_level_looks_complete():
    raw = report()
    raw["splits"][0]["report"]["failures"] = [{"stage": "shadows"}]
    assert not flagged(raw)


@pytest.mark.parametrize("test", [{}, {"min_p_value": .0625}, "missing"])
def test_incomplete_trial_metadata_preserves_other_findings(test):
    raw = report()
    raw["shadow_test"] = test
    assert [f["code"] for f in raw.summary()] == ["below_shadow"]


@pytest.mark.parametrize("votes", [2, 4])
def test_roundoff_cannot_turn_an_exact_half_into_disagreement(votes):
    raw = report()
    for i, entry in enumerate(raw["splits"]):
        vote = entry["report"]["consensus"][0]
        vote["family_above_shadow"]["forest"] = float(i < votes)
        vote["above_shadow_share"] = .5 if i < votes else .25
    row = raw["stability"][0]
    row["family_above_shadow_share"]["forest"] = math.nextafter(.5, 1) if votes == 2 else 1.
    row["above_shadow_share"] = .375 if votes == 2 else math.nextafter(.5, 0)
    assert flagged(raw) == {"private_b"}


@pytest.mark.parametrize("saved_half", [True, False])
def test_both_saved_and_recomputed_split_means_must_be_below_half(saved_half):
    raw = report()
    below = math.nextafter(.5, 0)
    forest = 4 * below - 1 if saved_half else 1.
    for entry in raw["splits"]:
        vote = entry["report"]["consensus"][0]
        vote["family_above_shadow"]["forest"] = forest
        vote["above_shadow_share"] = .5 if saved_half else below
    row = raw["stability"][0]
    row["family_above_shadow_share"]["forest"] = forest
    row["above_shadow_share"] = below
    assert flagged(raw) == {"private_b"}
