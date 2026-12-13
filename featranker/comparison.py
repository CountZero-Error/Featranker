"""Local rank comparisons and allowlisted, anonymous report summaries."""

import json
import math
from collections import Counter
from typing import Any, Dict, Optional


def _mode(report: dict) -> str:
    if not isinstance(report, dict):
        raise TypeError("[!] Expected a report dictionary.")
    mode = report.get("evaluation_mode", "held_out")
    keys = ("splits", "stability") if mode == "resampled" else ("models", "consensus")
    if (mode not in ("held_out", "resampled") or not isinstance(report.get("feature_groups"), dict)
            or not all(key in report for key in keys)):
        raise ValueError("[!] Expected a raw report, not a summary or comparison.")
    return mode


def _parts(report: dict) -> dict:
    if _mode(report) == "held_out":
        return {None: report}
    parts = {}
    for entry in report["splits"]:
        index, child = entry.get("split"), entry.get("report")
        if type(index) is not int or index in parts or _mode(child) != "held_out":
            raise ValueError("[!] Expected unique, numbered held-out split reports.")
        parts[index] = child
    return parts


def _ranks(report: dict) -> dict:
    key = "stability" if _mode(report) == "resampled" else "consensus"
    ranks = {}
    for row in report[key]:
        group, value = row["feature_group"], row["median_rank"]
        if (group not in report["feature_groups"] or group in ranks
                or type(value) not in (float, int) or not math.isfinite(value)):
            raise ValueError("[!] Expected a finite rank per unique feature group.")
        ranks[group] = value
    return ranks


def _voters(report: dict) -> dict:
    return {name: model.get("family", name) for name, model in report["models"].items()
            if model.get("in_consensus")}


def _overview(report: dict, parts: dict) -> dict:
    votes = [_voters(p) for p in parts.values()]
    return {
        "mode": _mode(report), "scoring": report.get("scoring"),
        "random_state": report.get("random_state"), "n_repeats": report.get("n_repeats"),
        "voters": sorted({name for v in votes for name in v}),
        "families": sorted({family for v in votes for family in v.values()}),
        "failures": len(report.get("failures", [])),
        "gates_off": sum(p.get("baseline_score") is None for p in parts.values()),
    }


def share_summary(report: dict) -> Dict[str, Any]:
    """Build exclusively from computed counts, generated labels and validated ranks."""
    parts, ranks = _parts(report), _ranks(report)
    groups = report["feature_groups"]
    labels = {name: f"X{i}" for i, name in enumerate(sorted({c for g in groups.values() for c in g}), 1)}
    votes: Counter = Counter()
    for child in parts.values():
        for name, model in child["models"].items():
            family = model.get("family", name)
            votes[name, family] += int(model.get("in_consensus") is True)
    families = {name: f"F{i}" for i, name in enumerate(sorted({f for _, f in votes}), 1)}
    aliases = {name: f"M{i}" for i, name in enumerate(sorted({m for m, _ in votes}), 1)}
    return {
        "kind": "featranker_summary", "summary_version": 1, "evaluation_mode": _mode(report),
        "n_splits": int(report.get("n_splits", 1)), "n_reported": len(parts),
        "gates_off": sum(p.get("baseline_score") is None for p in parts.values()),
        "failures": len(report.get("failures", [])),
        "groups": [
            {"group": f"G{i}", "features": [labels[c] for c in groups[name]],
             "median_rank": ranks.get(name)}
            for i, name in enumerate(sorted(groups, key=lambda g: (ranks.get(g, math.inf), g)), 1)
        ],
        "model_votes": [
            {"model": aliases[name], "family": families[family], "votes": count}
            for (name, family), count in sorted(votes.items())
        ],
    }


def compare(before: dict, after: dict) -> Dict[str, Any]:
    """Compare primary rankings. A change to the comparison population affects every rank."""
    from .importance import _public_params

    left, right = _parts(before), _parts(after)
    old, new = _ranks(before), _ranks(after)
    issues = []

    def issue(code: str, status: str = "incompatible", split: Optional[int] = None,
              side: Optional[str] = None, **details: Any) -> None:
        item: Dict[str, Any] = {"code": code, "status": status, **details}
        if split is not None:
            item["split"] = split
        if side:
            item["side"] = side
        issues.append(item)

    for side, report, parts in (("before", before, left), ("after", after, right)):
        if _mode(report) == "resampled":
            if not parts or len(parts) != report.get("n_splits") or sorted(parts) != list(range(len(parts))):
                issue("incomplete_splits", "unverified", side=side)
            if len(report["stability"]) != len(report["feature_groups"]):
                issue("incomplete_ranking", "unverified", side=side)
        for i, p in sorted(parts.items()):
            if p.get("baseline_score") is None:
                issue("gate_off", "unverified", i, side)
            if not p["consensus"] or not _voters(p):
                issue("empty_consensus", "unverified", i, side)
            elif len(p["consensus"]) != len(p["feature_groups"]):
                issue("incomplete_ranking", "unverified", i, side)
            if any(f.get("stage") != "evidence" for f in p.get("failures", [])):
                issue("model_failure", "unverified", i, side)

    def check(a: dict, b: dict, split: Optional[int] = None) -> None:
        ra, rb = a.get("run") or {}, b.get("run") or {}
        held = _mode(a) == "held_out"
        if a.get("scoring") != b.get("scoring"):
            issue("scoring_changed", split=split)
        if not a.get("scoring") or any(r.get("scorer_origin") != "sklearn" for r in (ra, rb)):
            issue("scorer_unverified", "unverified", split)
        if not a.get("provenance") or not b.get("provenance"):
            issue("missing_provenance", "unverified", split)
        elif a["provenance"] != b["provenance"]:
            issue("environment_changed", "unverified", split)
        if ra.get("registry_sha256") != rb.get("registry_sha256"):
            issue("registry_changed", "unverified", split)
        if a["feature_groups"] != b["feature_groups"]:
            issue("groups_changed", split=split)
        if any(a.get(k) != b.get(k) for k in (
            "shuffle", "shadows", "shadow_mode", "shadow_seed", "model_input", "top_k", "categorical", "missing"
        )) or ra.get("max_categories") != rb.get("max_categories"):
            issue("settings_changed", split=split)
        required = ("task", "data_sha256", "train_data_sha256" if held else "splits_sha256")
        if any(not r.get(k) for r in (ra, rb) for k in required):
            issue("missing_run_identity", "unverified", split)
        if any(r.get("fingerprint_scheme") != 3 for r in (ra, rb)):
            issue("legacy_fingerprint", "unverified", split)
        if any("train_max_samples" in r and not r.get("train_rows_sha256") for r in (ra, rb)):
            issue("training_rows_unknown", "unverified", split)
        for key, reason in (
            ("task", "task"), ("data_sha256", "data"), ("train_data_sha256", "training_data"),
            ("splits_sha256", "splits"), ("weights_sha256", "weights"),
            ("train_weights_sha256", "training_weights"), ("train_rows_sha256", "training_rows"),
            ("shuffle_groups_sha256", "shuffle_groups"),
            ("train_shuffle_groups_sha256", "training_shuffle_groups"),
        ):
            if key in required and (not ra.get(key) or not rb.get(key)):
                continue
            if key.endswith("data_sha256") and ra.get("fingerprint_scheme") != rb.get("fingerprint_scheme"):
                continue
            if ra.get(key) != rb.get(key):
                issue(reason + "_changed", split=split)
        if not held:
            return
        if any("max_samples" in p and "eval_rows_sha256" not in r for p, r in ((a, ra), (b, rb))):
            issue("evaluation_rows_unknown", "unverified", split)
        elif ra.get("eval_rows_sha256") != rb.get("eval_rows_sha256"):
            issue("evaluation_rows_changed", split=split)
        va, vb = _voters(a), _voters(b)
        if va.keys() != vb.keys():
            issue("voters_changed", split=split, added=sorted(vb.keys() - va.keys()),
                  removed=sorted(va.keys() - vb.keys()))
        if set(va.values()) != set(vb.values()) or any(va[m] != vb[m] for m in va.keys() & vb.keys()):
            issue("families_changed", split=split, before=va, after=vb)
        for name in sorted(va.keys() & vb.keys()):
            keys = ("params", "param_hashes", "components")
            pair = [p["models"][name] for p in (a, b)]
            if any(not m.get("qualified_class") or not all(isinstance(m.get(k), dict) for k in keys)
                   for m in pair):
                issue("voter_settings_unknown", "unverified", split)
                break
            first, second = (
                json.dumps([m["qualified_class"], *(_public_params(m[k]) for k in keys)], sort_keys=True)
                for m in pair
            )
            if first != second:
                issue("voter_settings_changed", split=split)
                break

    if _mode(before) != _mode(after):
        issue("mode_changed")
    else:
        check(before, after)
        if _mode(before) == "resampled":
            for i in sorted(left.keys() & right.keys()):
                check(left[i], right[i], i)

    status = "comparable"
    if issues:
        status = "incompatible" if any(i["status"] == "incompatible" for i in issues) else "unverified"
    groups = []
    for name in sorted(before["feature_groups"].keys() | after["feature_groups"].keys()):
        a, b = before["feature_groups"].get(name), after["feature_groups"].get(name)
        if a is None or b is None:
            change = "added" if a is None else "removed"
        else:
            change = "same" if a == b else "regrouped"
        delta = new[name] - old[name] if status == "comparable" and name in old and name in new else None
        groups.append(dict(feature_group=name, change=change, before_rank=old.get(name),
                           after_rank=new.get(name), delta=delta))
    return dict(status=status, issues=issues, before=_overview(before, left),
                after=_overview(after, right), groups=groups)
