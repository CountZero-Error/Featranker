"""Matched four-mask experiment for family_study.py. See ../FAMILIES.md."""

import json
import math
from functools import partial
from time import perf_counter

import numpy as np
from sklearn.metrics import get_scorer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from . import nested, run

ARMS = ("all", "share", "fam2", "union")
DATA = {d["name"]: d for d in run.DATASETS}


def masks(train, y, task, seed, smoke=False):
    selector = run._consensus(task, seed, smoke, min_shadow_share=.5).fit(train, y)
    report = selector.report_
    if report["failures"] or len(report["splits"]) != report["n_splits"]:
        raise ValueError(f"Incomplete fit {report['failures']}")
    rows = report["stability"]
    share = sorted(int(r["feature_group"][1:]) for r in rows if r["above_shadow_share"] >= .5)
    if share != np.flatnonzero(selector.support_).tolist():
        raise ValueError("Share mask differs from the fitted selector")
    fam2 = sorted(int(r["feature_group"][1:]) for r in rows if r["shadow_families"] >= 2)
    return dict(all=list(range(train.shape[1])), share=share, fam2=fam2,
                union=sorted(set(share) | set(fam2)))


def evaluate(x, y, task, seed, smoke=False):
    clf = task == "clf"
    y = LabelEncoder().fit_transform(y) if clf else np.asarray(y, dtype=float)
    train, test, fit_y, test_y = train_test_split(
        x, y, test_size=run.TEST_SIZE, random_state=seed, stratify=y if clf else None
    )
    errors = []
    start = perf_counter()
    try:
        columns = masks(train, fit_y, task, seed, smoke)
    except Exception as exc:
        errors.append(f"ranking {type(exc).__name__}: {exc}")
        columns = {"all": list(range(x.shape[1]))}
    elapsed = perf_counter() - start
    scores = {}
    for model in run.MODELS:
        scores[model] = dict.fromkeys(ARMS)
        for arm, indices in columns.items():
            try:
                if indices:
                    value = nested.score(model, task, seed, train, fit_y, test, test_y, indices, smoke)
                else:
                    value = run._dummy_score(task, get_scorer(run._scoring(task)), train, fit_y, test, test_y)
                if value is None or not math.isfinite(value):
                    raise ValueError("Missing or non-finite score")
                scores[model][arm] = value
            except Exception as exc:
                errors.append(f"{model} {arm} {type(exc).__name__}: {exc}")
    return dict(columns=columns, scores=scores, ranking_seconds=elapsed,
                dummy=[a for a, cols in columns.items() if not cols], errors=errors,
                status="error" if errors else "ok")


def trial(job, home):
    name, seed = job
    spec = DATA[name]
    row = dict(dataset=name, seed=seed, data_id=spec["data_id"], task=spec["task"])
    try:
        x, y, _ = run.load(spec["data_id"], home)
        row["shape"] = list(x.shape)
        if x.shape != (spec["rows"], spec["features"]) or len(y) != len(x):
            raise ValueError("Shape differs from preregistration")
        row.update(evaluate(x, y, spec["task"], seed))
    except Exception as exc:
        row.update(status="error", errors=[f"{type(exc).__name__}: {exc}"],
                   scores={m: dict.fromkeys(ARMS) for m in run.MODELS})
    return row


def check_pilot(rows):
    keys = [(r["dataset"], r["seed"], m) for r in rows for m in r["scores"]]
    if len(rows) != 12 or len(keys) != 36 or set(keys) != nested.expected(nested.PILOT):
        raise ValueError("Incomplete or duplicated pilot")
    archive = json.loads(nested.ARCHIVE.read_text())["rows"]
    baseline = {(r["dataset"], r["seed"], r["model"], r["arm"]): r for r in archive}
    for row in rows:
        name, seed = row["dataset"], row["seed"]
        spec = DATA[name]
        if (row["status"] != "ok" or row["errors"] or row["shape"] != [spec["rows"], spec["features"]]
                or set(row["columns"]) != set(ARMS)):
            raise ValueError(f"Failed pilot fit for {name} seed {seed}")
        for model, scores in row["scores"].items():
            if set(scores) != set(ARMS) or any(v is None or not math.isfinite(v) for v in scores.values()):
                raise ValueError(f"Incomplete pilot scores for {name} seed {seed}")
            for arm, ref in (("all", "all"), ("share", "fr_share")):
                old = baseline[name, seed, model, ref]
                expected = run._effective(old)
                if (expected is None or abs(scores[arm] - expected) > run.EPS
                        or len(row["columns"][arm]) != old["n_kept"]):
                    raise ValueError(f"Pilot differs from archive for {name} seed {seed} {model} {arm}")


def run_stage(stage, out, workers, home, info, execute):
    pilot = stage == "pilot"
    previous = [] if pilot else nested.resume(out / "pilot.json", info)
    if not pilot:
        check_pilot(previous)
    jobs = [(name, seed) for name, spec in DATA.items()
            if (spec["data_id"] in nested.PILOT) == pilot for seed in range(3)]
    jobs.sort(key=lambda j: j[0] != "pol")
    rows = execute(stage, out, jobs, partial(trial, home=home), workers, info, previous)
    if pilot:
        check_pilot(rows)
    return rows
