"""Check the staged results and summarize the paired experiments in FAMILIES.md."""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from timeit import repeat

import family_study as study
from benchmarks.realdata import families, nested, run
from featranker import summary

KEYS = ("study", "task", "group", "mode", "seed")
PRIMARY = ("signal", "clf", "fast", "joint")
NULL = ("null", *PRIMARY[1:])


def key(row):
    return tuple(row[k] for k in KEYS)


def check_jobs(stage, rows):
    if Counter(map(key, rows)) != Counter(study.synthetic_jobs(stage)):
        raise ValueError(f"Incomplete or duplicated {stage} grid")
    for row in rows:
        if row["status"] != "ok":
            continue
        roles = row["roles"]
        inputs = [name for names in roles.values() for name in names]
        if (sorted(inputs) != [f"f{i}" for i in range(10)]
                or set(row["selected"]) != set(study.cal.RULES)
                or any(len(v) != len(set(v)) or set(v) - set(inputs) for v in row["selected"].values())):
            raise ValueError(f"Invalid selection for {key(row)}")


def replay_differences(rows):
    old = {key(r): r for r in json.loads(study.ARCHIVE.read_text())["runs"]}
    differences = []
    for r in rows:
        ref = old[key(r)]
        if ref["roles"] != r["roles"]:
            raise ValueError(f"Column roles changed for {key(r)}")
        changed = [rule for rule, values in ref["selected"].items()
                   if r["status"] != "ok" or set(values) != set(r["selected"][rule])]
        if changed:
            differences.append(dict(run=list(key(r)), rules=changed))
    return differences


def rule_counts(rows, rule):
    """Count names against input groups, including runs with no consensus."""
    both = signal = noise = any_noise = neutral = selected = 0
    recall = Counter()
    for row in rows:
        roles = row["roles"]
        choices = row["selected"]
        if rule == "added":
            keep = set(choices["fam2"]) - set(choices["share"])
        elif rule == "union":
            keep = set(choices["fam2"]) | set(choices["share"])
        else:
            keep = set(choices[rule])
        names = roles["signal"]
        recall.update(k for k, name in zip("abcde", names) if name in keep)
        both += bool(names) and set(names[2:4]) <= keep
        signal += len(keep.intersection(names))
        neutral += len(keep.intersection(roles["neutral"]))
        hits = len(keep.intersection(roles["noise"]))
        noise += hits
        any_noise += bool(hits)
        selected += len(keep)
    return dict(selected=selected, signal=signal, by_role=dict(recall), both=both,
                neutral=neutral, noise=noise, runs_with_noise=any_noise)


def cell(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    return dict(runs=len(rows), errors=len(rows) - len(ok),
                failures=sum(len(r["failures"]) for r in ok),
                ungated=sum(r["ungated"] for r in ok),
                no_consensus=sum(r["empty_splits"] == 10 for r in ok),
                empty_splits=sum(r["empty_splits"] for r in ok),
                median_seconds=median(r["seconds"] for r in ok) if ok else None,
                noise_inputs=sum(len(r["roles"]["noise"]) for r in ok),
                rules={k: rule_counts(ok, k) for k in (*study.cal.RULES, "added", "union")})


def primary_passes(signal, null):
    return (all(c["runs"] == 30 and not (c["errors"] or c["failures"] or c["ungated"])
                for c in (signal, null))
            and signal["rules"]["fam2"]["both"] >= 27 and null["noise_inputs"] == 300
            and null["rules"]["fam2"]["noise"] <= 15)


def real_summary(rows):
    expected = {(name, seed) for name in families.DATA for seed in range(3)}
    if len(rows) != len(expected) or {(r["dataset"], r["seed"]) for r in rows} != expected:
        raise ValueError("Incomplete or duplicated real-data grid")
    pairs = defaultdict(list)
    changed = missing = dummy = added = 0
    for row in rows:
        cols = row.get("columns", {})
        if "union" in cols:
            if cols["union"] != sorted(set(cols["share"]) | set(cols["fam2"])):
                raise ValueError("Invalid union mask")
            changed += cols["union"] != cols["share"]
            added += len(cols["union"]) - len(cols["share"])
        dummy += len(row.get("dummy", [])) * len(run.MODELS)
        for model in run.MODELS:
            scores = row["scores"][model]
            missing += sum(scores[a] is None for a in families.ARMS)
            pairs[row["dataset"], model].append(scores)
    deltas = []
    counts = {}
    for a, b in [("share", "all"), ("fam2", "all"), ("union", "all"), ("union", "share")]:
        totals = Counter(within=0, better=0, worse=0, incomplete=0)
        for (name, model), values in sorted(pairs.items()):
            diffs = [s[a] - s[b] for s in values if s[a] is not None and s[b] is not None]
            delta = mean(diffs) if len(diffs) == 3 else None
            if delta is None:
                totals["incomplete"] += 1
            elif abs(delta) <= run.WITHIN + run.EPS:
                totals["within"] += 1
            else:
                totals["better" if delta > 0 else "worse"] += 1
            deltas.append(dict(dataset=name, model=model, arm=a, reference=b, delta=delta))
        counts[f"{a}-{b}"] = dict(totals)
    return dict(changed_masks=changed, added=added, missing=missing, dummy=dummy,
                errors=sum(r["status"] != "ok" for r in rows), counts=counts, deltas=deltas)


def summarize(replay, synthetic, real):
    check_jobs("replay", replay)
    check_jobs("synthetic", synthetic)
    families.check_pilot(real[:12])
    groups = defaultdict(list)
    for r in synthetic:
        groups[key(r)[:-1]].append(r)
    cells = {k: cell(rows) for k, rows in groups.items()}
    return dict(replay_differences=replay_differences(replay),
                primary_passes=primary_passes(cells[PRIMARY], cells[NULL]),
                synthetic=[dict(zip(KEYS[:-1], k), **v) for k, v in cells.items()],
                real=real_summary(real))


def measure(rows):
    primary = [r for r in rows if key(r)[:-1] == PRIMARY]
    if sorted(r["seed"] for r in primary) != list(study.SEEDS):
        raise ValueError("Expected all 30 primary runs once")
    timings = []
    calls = 1000
    for row in primary:
        evidence = row["evidence"]
        # The compact snapshot omits n_splits. shadow_test uses the same denominator.
        report = dict(evidence, n_splits=evidence["shadow_test"]["n_trials"])
        wanted = set(row["selected"]["fam2"]) - set(row["selected"]["share"])
        flags = summary._family_disagreement(report)
        actual = set(flags[0]["evidence"]["groups"]) if flags else set()
        if actual != wanted:
            raise ValueError(f"Flag mismatch for seed {row['seed']}")
        times = repeat(lambda: summary._family_disagreement(report), number=calls, repeat=5)
        seconds = median(times) / calls
        timings.append(dict(seed=row["seed"], flags=len(actual), seconds=seconds,
                            fraction=seconds / row["seconds"]))
    return dict(summary_sha256=hashlib.sha256(Path(summary.__file__).read_bytes()).hexdigest(),
                calls_per_batch=calls, batches=5, timings=timings,
                median_seconds=median(t["seconds"] for t in timings),
                median_fraction=median(t["fraction"] for t in timings))


def collect(root, output):
    raw = {name: json.loads((root / f"{name}.json").read_text())
           for name in ("replay", "synthetic", "real")}
    if raw["replay"]["metadata"] != raw["synthetic"]["metadata"]:
        raise ValueError("Synthetic inputs changed after replay")
    for data in raw.values():
        if data["metadata"]["package"]["source_sha256"] != study.SOURCE:
            raise ValueError("Wrong package source")
    pilot = nested.resume(root / "pilot.json", raw["real"]["metadata"])
    if len(pilot) != 12 or pilot != raw["real"]["runs"][:12]:
        raise ValueError("Pilot evidence changed")
    result = summarize(*(data["runs"] for data in raw.values()))
    if result["primary_passes"]:
        result["timing"] = measure(raw["synthetic"]["runs"])
    output.mkdir(parents=True, exist_ok=False)
    for name, data in raw.items():
        # One line per run keeps the reviewable evidence small.
        with (output / f"{name}.json").open("x", encoding="utf-8") as f:
            f.write('{"metadata":' + json.dumps(data["metadata"]) + ',"runs":[\n')
            f.write(",\n".join(json.dumps(r, allow_nan=False, separators=(",", ":")) for r in data["runs"]))
            f.write("\n]}\n")
    nested.save(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = study.Parser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        results = collect(args.runs, args.output)
    except (ValueError, OSError, KeyError) as error:
        sys.exit(f"[x] {error}")
    print(f"[+] Saved evidence to {args.output}")
    print(f"[*] Synthetic primary checks passed = {results['primary_passes']}")
    if "timing" in results:
        print(f"[*] Median extra cost was {results['timing']['median_fraction']:.7%} of ranking time")
