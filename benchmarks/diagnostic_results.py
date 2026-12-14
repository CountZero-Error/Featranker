"""Summarize the final diagnostic study without fitting or downloading data."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

import diagnostic_study as study
from benchmarks.realdata import families, nested, run

CONTRASTS = (("plus", "share"), ("plus", "all"), ("share", "all"), ("plus", "nested"))


def paired(scores, arm, reference):
    differences = [s[arm] - s[reference] for s in scores if s[arm] is not None and s[reference] is not None]
    if len(differences) != 3:
        return None, "incomplete"
    delta = mean(differences)
    if abs(delta) <= run.WITHIN + run.EPS:
        return delta, "within"
    return delta, "better" if delta > 0 else "worse"


def summarize(rows):
    """Call after checking keys, archived full scores, and replaying the flags."""
    by_key = {(r["dataset"], r["seed"]): r for r in rows}
    history = {(r["dataset"], r["seed"], m["model"]): m["score"]
               for r in json.loads(study.NESTED.read_text())["runs"] for m in r["rows"]}
    counts = {f"{a}-{b}": Counter(within=0, better=0, worse=0, incomplete=0) for a, b in CONTRASTS}
    datasets = {}
    for name in families.DATA:
        runs = [by_key[name, seed] for seed in range(3)]
        widths = {arm: [len(r["columns"][arm]) for r in runs] for arm in study.ARMS}
        changes = {}
        for model in run.MODELS:
            scores = [dict(r["scores"][model], nested=history[name, r["seed"], model]) for r in runs]
            changes[model] = {}
            for a, b in CONTRASTS:
                delta, band = paired(scores, a, b)
                changes[model][f"{a}-{b}"] = delta
                counts[f"{a}-{b}"][band] += 1
        datasets[name] = dict(widths=widths, mean_deltas=changes)
    flags = sum(bool(r["flags"]) for r in rows)
    withheld = sum(bool(r["withheld"]) for r in rows)
    return dict(
        runs=len(rows), scores=sum(v is not None for r in rows for s in r["scores"].values() for v in s.values()),
        flagged_runs=flags, flagged_groups=sum(len(r["flags"]) for r in rows),
        silent_runs=sum(bool(r["silent"]) for r in rows), silent_splits=sum(len(r["silent"]) for r in rows),
        withheld_runs=withheld, withheld_groups=sum(len(r["withheld"]) for r in rows),
        ordinary_no_flag=sum(not (r["flags"] or r["silent"] or r["withheld"]) for r in rows),
        dummy_masks=sum(len(r["dummy"]) for r in rows), failed_runs=sum(bool(r["errors"]) for r in rows),
        mean_retained={a: mean(len(r["columns"][a]) / r["shape"][1] for r in rows) for a in ("share", "plus")},
        median_ranking_seconds=median(r["ranking_seconds"] for r in rows),
        median_run_seconds=median(r["seconds"] for r in rows), counts=counts, datasets=datasets,
    )


def replay(rows):
    # The first twelve records preserve the pilot without storing a second copy.
    pilot = rows[:3 * len(nested.PILOT)]
    study.check(pilot, pilot=True)
    study.check(rows, pilot=False)
    result = summarize(rows)
    result["pilot_sha256"] = hashlib.sha256(json.dumps(pilot, sort_keys=True).encode()).hexdigest()
    return result


def collect(root, check):
    info = study.metadata()
    rows = nested.resume(root / "full.json", info)
    result = replay(rows)
    if check:
        if result != json.loads((root / "summary.json").read_text()):
            raise ValueError("Summary differs from archived evidence")
    else:
        if nested.resume(root / "pilot.json", info) != rows[:3 * len(nested.PILOT)]:
            raise ValueError("Pilot changed after expansion")
        nested.save(root / "summary.json", result)
        print(f"[+] Wrote {root / 'summary.json'}")
    print(f"[+] Verified {len(rows)} rankings and {result['scores']} held-out scores")


if __name__ == "__main__":
    parser = study.Parser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true", help="Verify the archived results without writing files")
    try:
        args = parser.parse_args()
        collect(args.directory, args.check)
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"[x] {exc}")
