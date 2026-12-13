"""Run the paired subset follow-up. See NESTED.md for the fixed design."""

import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import get_scorer
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

from examples.compare_subsets import choose_k
from featranker.importance import _build_stability

from . import run

PILOT = (6, 1487, 42730, 216)
ARCHIVE = run.HERE.parent / "results/realdata/realdata-20261212-audit.json"


def grid(width):
    sizes = {1, 2, 3, 5, *(math.ceil(width * f) for f in (.25, .5, .75))}
    return sorted(k for k in sizes if k < width)


def columns(report, k):
    # Each column is a singleton xN. Changing k can reorder tied median ranks.
    order = _build_stability(report["splits"], report["n_splits"], k)
    if len(order) < k:
        raise ValueError("Insufficient ranked groups")
    return sorted(int(r["feature_group"][1:]) for r in order[:k])


def masks(x, y, task, seed, ks, smoke=False):
    selector = run._consensus(task, seed, smoke, k=ks[0]).fit(x, y)
    report = selector.report_
    if report["failures"] or any(not s["report"]["consensus"] for s in report["splits"]):
        raise ValueError("Incomplete selector fit")
    return {k: columns(report, k) for k in ks}


def score(model, task, seed, train, y, test, target, columns, smoke):
    pipeline = run._downstream(model, task, seed, 20 if smoke else 200)
    pipeline.fit(train[:, columns], y)
    value = float(get_scorer(run._scoring(task))(pipeline, test[:, columns], target))
    if not math.isfinite(value):
        raise ValueError("Nonfinite score")
    return value


def evaluate(x, y, task, seed, smoke=False):
    start = perf_counter()
    clf = task == "clf"
    y = LabelEncoder().fit_transform(y) if clf else np.asarray(y, dtype=float)
    train, test = train_test_split(np.arange(len(y)), test_size=run.TEST_SIZE, random_state=seed,
                                   stratify=y if clf else None)
    width = x.shape[1]
    ks, all_cols = grid(width), list(range(width))
    failures = []

    def rank(indices, sizes, stage):
        try:
            return masks(x[indices], y[indices], task, seed, sizes, smoke)
        except Exception as exc:
            failures.append(f"{stage} ranking {type(exc).__name__}: {exc}")
            return {}

    def measure(model, a, b, cols, stage):
        if cols is None:
            return None
        try:
            return score(model, task, seed, x[a], y[a], x[b], y[b], cols, smoke)
        except Exception as exc:
            failures.append(f"{stage} {model} width={len(cols)} {type(exc).__name__}: {exc}")
            return None

    cv = (StratifiedKFold if clf else KFold)(3, shuffle=True, random_state=seed)
    deltas = {m: {k: [] for k in ks} for m in run.MODELS}
    for fold, (fit, valid) in enumerate(cv.split(train, y[train])):
        a, b = train[fit], train[valid]
        stage = f"inner {fold}"
        subsets = rank(a, ks, stage)
        for model in run.MODELS:
            full = measure(model, a, b, all_cols, stage)
            for k in ks:
                value = measure(model, a, b, subsets.get(k), stage)
                deltas[model][k].append(None if value is None or full is None else value - full)

    choices = {m: choose_k(deltas[m], run.WITHIN) for m in run.MODELS}
    selected = sorted({k for k in choices.values() if k is not None})
    subsets = rank(train, selected, "outer") if selected else {}
    rows = []
    for m, k in choices.items():
        cols = all_cols if k is None else subsets.get(k)
        full = measure(m, train, test, all_cols, "outer")
        value = full if k is None else measure(m, train, test, cols, "outer")
        rows.append(dict(model=m, k=k, inner_deltas=deltas[m], columns=cols,
                         n_kept=len(cols) if cols is not None else None, full=full, score=value,
                         delta=None if full is None or value is None else value - full))
    return dict(seed=seed, width=width, rows=rows, failures=failures, seconds=perf_counter() - start)


def trial(spec, seed, home):
    x, y, _ = run.load(spec["data_id"], home)
    if x.shape != (spec["rows"], spec["features"]):
        raise ValueError(f"Unexpected shape for {spec['name']}")
    return dict(dataset=spec["name"], **evaluate(x, y, spec["task"], seed))


def save(path, data):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")
    os.replace(tmp, path)


def resume(path, metadata):
    if not path.exists():
        return []
    saved = json.loads(path.read_text())
    if saved["metadata"] != metadata:
        raise ValueError(f"Study metadata changed. Use a new directory for {path.name}")
    return saved["runs"]


def expected(ids):
    return {(d["name"], s, m) for d in run.DATASETS if d["data_id"] in ids
            for s in range(3) for m in run.MODELS}


def check_pilot(runs, baseline):
    keys = [(r["dataset"], r["seed"], row["model"]) for r in runs for row in r["rows"]]
    if len(keys) != 36 or set(keys) != expected(PILOT):
        raise ValueError("Pilot incomplete or duplicated")
    for r in runs:
        for row in r["rows"]:
            ref = baseline[r["dataset"], r["seed"], row["model"], "all"]
            ds = row["inner_deltas"]
            if (r["failures"] or sorted(map(int, ds)) != grid(r["width"])
                    or any(len(v) != 3 or None in v for v in ds.values())
                    or row["delta"] is None or abs(row["full"] - ref) > run.EPS):
                raise ValueError(f"Pilot check failed for {r['dataset']} seed {r['seed']}")


def summarize(runs, baseline):
    counts = {}
    for arm in run.ARMS:
        pairs = {}
        for r in runs:
            for row in r["rows"]:
                key = r["dataset"], row["model"]
                ref = baseline[r["dataset"], r["seed"], row["model"], arm]
                values = pairs.setdefault(key, [])
                if row["score"] is not None and ref is not None:
                    values.append(row["score"] - ref)
        means = [np.mean(v) for v in pairs.values() if len(v) == 3]
        better = sum(bool(v > run.WITHIN + run.EPS) for v in means)
        worse = sum(bool(v < -run.WITHIN - run.EPS) for v in means)
        counts[arm] = dict(better=better, worse=worse, within=len(means)-better-worse,
                           incomplete=len(pairs)-len(means))
    rows = [row for r in runs for row in r["rows"]]
    return dict(comparisons=counts, fallbacks=sum(row["k"] is None for row in rows),
                missing=sum(row["delta"] is None for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "expand"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-home")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    archive = json.loads(ARCHIVE.read_text())
    baseline = {(r["dataset"], r["seed"], r["model"], r["arm"]): run._effective(r)
                for r in archive["rows"]}
    digest = hashlib.sha256()
    for p in (Path(__file__), run.HERE / "NESTED.md", Path(run.__file__), ARCHIVE,
              run.HERE.parents[1] / "examples/compare_subsets.py"):
        digest.update(p.read_bytes())
    meta = dict(versions=run._versions(), study_sha256=digest.hexdigest(),
                source_sha256=run._featranker_info(None)["source_sha256"])
    pilot_path = args.out / "pilot.json"
    piloting = args.stage == "pilot"
    path = pilot_path if piloting else args.out / "nested.json"
    with run._locked(pilot_path, parser):
        pilot = resume(pilot_path, meta)
        if not piloting:
            check_pilot(pilot, baseline)
        runs = pilot if piloting else resume(path, meta) or pilot.copy()
        done = {(r["dataset"], r["seed"]) for r in runs}
        work = [(d, s) for d in run.DATASETS if not piloting or d["data_id"] in PILOT
                for s in range(3) if (d["name"], s) not in done]
        # Start the most expensive remaining dataset first.
        work.sort(key=lambda pair: pair[0]["name"] != "pol")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(trial, d, s, args.data_home) for d, s in work]
            for job in as_completed(jobs):
                result = job.result()
                runs.append(result)
                runs.sort(key=lambda r: (r["dataset"], r["seed"]))
                save(path, dict(metadata=meta, runs=runs))
                print(f"[*] {result['dataset']} seed {result['seed']}, "
                      f"{len(result['failures'])} failures, {len(runs)} splits saved", flush=True)
        if piloting:
            check_pilot(runs, baseline)
        else:
            keys = [(r["dataset"], r["seed"], row["model"]) for r in runs for row in r["rows"]]
            if len(keys) != 117 or set(keys) != expected([d["data_id"] for d in run.DATASETS]):
                raise ValueError("Missing or duplicate study rows")
        summary = summarize(runs, baseline)
        output = dict(metadata=meta, completed=datetime.now(timezone.utc).isoformat(),
                      runs=runs, summary=summary)
        if not piloting:
            output["pilot_completed"] = json.loads(pilot_path.read_text())["completed"]
        save(path, output)
        print(f"[+] {args.stage} {summary}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit("[x] " + " ".join(str(error).splitlines()))
