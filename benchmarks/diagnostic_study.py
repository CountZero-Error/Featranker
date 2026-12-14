"""Run the preregistered study of Report.summary(). See DIAGNOSTIC.md."""

import hashlib
import json
import math
import sys
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import get_scorer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from benchmarks.realdata import families, nested, run
from family_study import Parser, execute
from featranker import Report

HERE = Path(__file__).resolve().parent
FAMILY = HERE / "results/families-20261214/real.json"
NESTED = HERE / "results/realdata/nested-20261212.json"
SPLITS = HERE / "results/diagnostic-20261214/splits.json"
RELEASE = "3a5eed94c1d340468cc66f0cd6240c055083e09e"
SOURCE = "635db2588e32e21fcd11afcc6095d98437712d3b41a6b7e7c9c720e6dcf3ee89"
ARMS = ("all", "share", "plus")


def snapshot(report):
    """Only the inputs to the finding. Keep per-split votes for independent replay."""
    def take(row, fields):
        return {key: row[key] for key in fields if key in row}

    saved = take(report, ("evaluation_mode", "n_splits", "failures", "shadow_test", "shadows", "feature_groups"))
    fields = ("feature_group", "family_above_shadow_share", "above_shadow_share", "shadow_families",
              "n_splits_ranked", "split_ranks")
    saved["stability"] = [take(row, fields) for row in report["stability"]]
    saved["splits"] = []
    for entry in report["splits"]:
        child = entry["report"]
        compact = take(child, ("baseline_score", "failures", "shadows"))
        compact["consensus"] = [take(row, ("feature_group", "above_shadow_share", "family_above_shadow"))
                                for row in child["consensus"]]
        saved["splits"].append(dict(split=entry["split"], report=compact))
    return saved


def decision(report, share, width):
    flags = next((sorted(f["evidence"]["groups"]) for f in report.summary()
                  if f["code"] == "family_disagreement"), [])
    extra = {name for group in flags for name in report["feature_groups"][group]}
    plus = sorted(set(share) | {i for i in range(width) if f"x{i}" in extra})
    # Count candidates the finding did not emit, without letting them enter plus.
    withheld = sorted(r["feature_group"] for r in report["stability"]
                      if r["above_shadow_share"] < .5 and r["shadow_families"] >= 2
                      and r["feature_group"] not in flags)
    silent = [s["split"] for s in report["splits"] if not s["report"]["consensus"]]
    return dict(columns=dict(all=list(range(width)), share=share, plus=plus), flags=flags,
                silent=silent, withheld=withheld, evidence=snapshot(report))


def evaluate(x, y, task, seed):
    clf = task == "clf"
    y = LabelEncoder().fit_transform(y) if clf else np.asarray(y, dtype=float)
    a, b = train_test_split(np.arange(len(y)), test_size=run.TEST_SIZE, random_state=seed,
                            stratify=y if clf else None)
    train, target = x[a], y[a]
    errors = []
    start = perf_counter()
    try:
        selector = run._consensus(task, seed, False, min_shadow_share=.5, shadow_mode="joint").fit(train, target)
        report = selector.report_
        if report["failures"] or len(report["splits"]) != report["n_splits"]:
            raise ValueError(f"Incomplete ranking {report['failures']}")
        result = decision(report, selector.get_support(indices=True).tolist(), x.shape[1])
    except Exception as exc:
        errors.append(f"ranking {type(exc).__name__}: {exc}")
        result = dict(columns={"all": list(range(x.shape[1]))})
    elapsed = perf_counter() - start
    test, held = x[b], y[b]
    scores = {}
    for model in run.MODELS:
        scores[model] = dict.fromkeys(ARMS)
        cache = {}
        for arm, cols in result["columns"].items():
            key = tuple(cols)
            if key not in cache:
                try:
                    if cols:
                        value = nested.score(model, task, seed, train, target, test, held, cols, False)
                    else:
                        value = run._dummy_score(task, get_scorer(run._scoring(task)), train, target, test, held)
                    if value is None or not math.isfinite(value):
                        raise ValueError("Missing or nonfinite score")
                    cache[key] = value
                except Exception as exc:
                    cache[key] = None
                    errors.append(f"{model} {arm} {type(exc).__name__}: {exc}")
            scores[model][arm] = cache[key]
    return dict(**result, scores=scores, ranking_seconds=elapsed, seconds=perf_counter() - start,
                test_sha256=hashlib.sha256(b.astype("<i8").tobytes()).hexdigest(),
                dummy=[k for k, cols in result["columns"].items() if not cols],
                status="error" if errors else "ok", errors=errors)


def trial(job, home):
    name, seed = job
    spec = families.DATA[name]
    row = dict(dataset=name, seed=seed, data_id=spec["data_id"], task=spec["task"])
    try:
        x, y, names = run.load(spec["data_id"], home)
        row["shape"] = list(x.shape)
        if x.shape != (spec["rows"], spec["features"]) or len(y) != len(x):
            raise ValueError("Unexpected dataset shape")
        digest = hashlib.sha256(x.astype("<f8", copy=False).tobytes())
        digest.update(json.dumps([names, y.tolist()], default=str).encode())
        row["data_sha256"] = digest.hexdigest()
        row.update(evaluate(x, y, spec["task"], seed))
    except Exception as exc:
        row.update(status="error", errors=[f"{type(exc).__name__}: {exc}"],
                   scores={m: dict.fromkeys(ARMS) for m in run.MODELS})
    return row


def check(rows, pilot):
    """Validate each checkpoint and both historical baselines before using them."""
    keys = {(name, seed) for name, d in families.DATA.items() for seed in range(3)
            if not pilot or d["data_id"] in nested.PILOT}
    if len(rows) != len(keys) or {(r["dataset"], r["seed"]) for r in rows} != keys:
        raise ValueError("Incomplete or duplicate study grid")
    audit = {(r["dataset"], r["seed"], r["model"], r["arm"]): r
             for r in json.loads(nested.ARCHIVE.read_text())["rows"]}
    prior = {(r["dataset"], r["seed"]): r for r in json.loads(FAMILY.read_text())["runs"]}
    historical = {(r["dataset"], r["seed"], m["model"]): m
                  for r in json.loads(NESTED.read_text())["runs"] for m in r["rows"]}
    inputs = json.loads(SPLITS.read_text())
    for row in rows:
        name, seed = row["dataset"], row["seed"]
        spec = families.DATA[name]
        width = spec["features"]
        if row["status"] != "ok" or row["errors"]:
            raise ValueError(f"Failed {name} seed {seed}: {row['errors']}")
        if (row["shape"] != [spec["rows"], width] or row["data_id"] != spec["data_id"]
                or row["task"] != spec["task"] or set(row["scores"]) != set(run.MODELS)
                or row["data_sha256"] != inputs[name]["data"]
                or row["test_sha256"] != inputs[name]["seeds"][seed]):
            raise ValueError(f"Invalid inputs for {name} seed {seed}")
        report = Report(row["evidence"])
        share = prior[name, seed]["columns"]["share"]
        replay = decision(report, share, width)
        supported = sorted(int(r["feature_group"][1:]) for r in report["stability"]
                           if r["above_shadow_share"] >= .5)
        if (report["n_splits"] != 5 or len(report["splits"]) != 5 or report["failures"]
                or supported != share or any(row[k] != v for k, v in replay.items())):
            raise ValueError(f"Mask or diagnostic mismatch for {name} seed {seed}")
        for model, scores in row["scores"].items():
            if set(scores) != set(ARMS) or any(v is None or not math.isfinite(v) for v in scores.values()):
                raise ValueError(f"Incomplete scores for {name} seed {seed} {model}")
            if row["columns"]["plus"] == share and scores["plus"] != scores["share"]:
                raise ValueError("Identical masks scored differently")
            for arm, old in (("all", "all"), ("share", "fr_share")):
                ref = audit[name, seed, model, old]
                if (len(row["columns"][arm]) != ref["n_kept"]
                        or abs(scores[arm] - run._effective(ref)) > run.EPS):
                    raise ValueError(f"Audit mismatch for {name} seed {seed} {model} {arm}")
            if abs(scores["all"] - historical[name, seed, model]["full"]) > run.EPS:
                raise ValueError(f"Nested baseline mismatch for {name} seed {seed} {model}")


def metadata():
    package = run._featranker_info(RELEASE)
    del package["file"]
    if package["version"] != "2.2.0" or package["source_sha256"] != SOURCE:
        raise ValueError("Use the frozen 2.2.0 source in DIAGNOSTIC.md")
    versions = run._versions()
    history = json.loads(NESTED.read_text())["metadata"]
    files = [Path(nested.__file__), run.HERE / "NESTED.md", Path(run.__file__), nested.ARCHIVE,
             HERE.parent / "examples/compare_subsets.py"]
    # Both studies split the same row order with the same sklearn version and parameters.
    if (versions != history["versions"]
            or hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest() != history["study_sha256"]):
        raise ValueError("Nested split protocol or environment changed")
    files.extend([Path(__file__), HERE / "DIAGNOSTIC.md", HERE / "family_study.py",
                  Path(families.__file__), FAMILY, NESTED, SPLITS])
    inputs = {f.resolve().relative_to(HERE.parent).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in files}
    return dict(package=package, versions=versions, inputs=inputs)


def main():
    parser = Parser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "full"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-home")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    out = args.out.resolve()
    pilot = args.stage == "pilot"
    with run._locked(out / "pilot.json", parser):
        info = metadata()
        previous = [] if pilot else nested.resume(out / "pilot.json", info)
        if not pilot:
            check(previous, pilot=True)
        jobs = [(name, seed) for name, spec in families.DATA.items()
                if (spec["data_id"] in nested.PILOT) == pilot for seed in range(3)]
        jobs.sort(key=lambda j: j[0] != "pol")
        rows = execute(args.stage, out, jobs, partial(trial, home=args.data_home),
                       args.workers, info, previous)
        check(rows, pilot)
        print(f"[+] Verified {len(rows) * len(run.MODELS)} comparisons in {args.stage}.json")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f"[x] {exc}")
