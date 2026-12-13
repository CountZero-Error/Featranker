"""Reproduce the preregistered stages in FAMILIES.md on the frozen package."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

import calibration as cal
from benchmarks.realdata import nested, run

RELEASE = "f5f4cdc309cc1631fafe5f9bbcd783e25abfcb38"
SOURCE = "07912c16fa042e6516fa96160c1795cad34c50e07c76f4303c710c4936d33d4d"
ARCHIVE = cal.HERE / "results/20261120-calibration.json"
DESIGNS = ("signal", "hard", "xor", "correlated", "additive", "null")
SEEDS = range(200, 230)


def synthetic_jobs(stage):
    designs = (("signal", cal.SIGNAL_SEEDS), ("null", cal.NULL_SEEDS)) if stage == "replay" else (
        (name, SEEDS) for name in DESIGNS
    )
    return [job for name, seeds in designs
            for job in product([name], cal.TASKS, cal.GROUPS, cal.MODES, seeds)]


def generate(design, task, seed):
    if design == "null":
        return cal.make_null(task, seed)
    data = cal.run.make_data(task, seed, design == "hard")
    if design in ("signal", "hard"):
        return data
    rng = np.random.default_rng([seed, 308])
    a, b, c, d, e = (data.X[:, data.names.index(name)] for name in data.roles["signal"])
    residual = rng.standard_normal(len(a))
    if design == "correlated":
        proxy = data.roles["noise"].pop(0)
        data.roles["neutral"].append(proxy)
        data.X[:, data.names.index(proxy)] = 0.9 * c + np.sqrt(0.19) * residual
        return data
    if design == "xor":
        term = np.where((c > 0) != (d > 0), 2.0, -2.0)
    elif design == "additive":
        term = np.sqrt(2) * (c + d)
    else:
        raise ValueError(design)
    y = 2 * a + 3 * (b > 0) + term + 1.5 * e + residual
    if task == "clf":
        y = (rng.random(len(a)) < 1 / (1 + np.exp(-(y - 1.5)))).astype(int)
    return data._replace(y=y)


def synthetic(job):
    design, task, group, mode, seed = job
    data = generate(design, task, seed)
    row = dict(study=design, task=task, group=group, mode=mode, seed=seed, roles=data.roles)
    start = perf_counter()
    try:
        report = cal.featranker_report(task, data.X, data.y, data.names, group, mode, seed)
        row["seconds"] = perf_counter() - start
        splits = [s["report"] for s in report["splits"]]
        rows = report["stability"]
        if len(splits) != 10 or (rows and sorted(r["feature_group"] for r in rows) != data.names):
            raise ValueError("Incomplete ranking")
        selected = cal.apply_rules(rows)
        row.update(status="ok", selected=selected, failures=report["failures"],
                   empty_splits=sum(not s["consensus"] for s in splits),
                   ungated=sum(s["baseline_score"] is None for s in splits))
        if job[:4] == ("signal", "clf", "fast", "joint") and seed in SEEDS:
            # Preserve the inputs needed to time the diagnostic without refitting.
            row["evidence"] = dict(evaluation_mode="resampled", stability=rows,
                                   failures=report["failures"], shadow_test=report.get("shadow_test"),
                                   splits=[dict(split=s["split"], report={
                                       key: s["report"][key] for key in ("baseline_score", "consensus")
                                   }) for s in report["splits"]])
    except Exception as error:
        row.update(status="error", error=f"{type(error).__name__}: {error}",
                   seconds=perf_counter() - start)
    return row


def metadata(files):
    package = run._featranker_info(RELEASE)
    del package["file"]
    if package["source_sha256"] != SOURCE or package["version"] != "2.1.0":
        raise ValueError("Use the frozen release on PYTHONPATH as shown in FAMILIES.md")
    versions = run._versions()
    versions.update({k: version(k) for k in ("catboost", "xgboost")})
    paths = [Path(__file__), cal.HERE / "FAMILIES.md", Path(nested.__file__), Path(run.__file__), *files]
    hashes = {p.resolve().relative_to(cal.HERE.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in paths}
    return dict(package=package, versions=versions, inputs=hashes)


def execute(stage, out, jobs, worker, workers, inputs, initial=()):
    """Only the coordinator writes. Each stage resumes against identical inputs."""
    root = out / stage
    root.mkdir(exist_ok=True)
    manifest = root / "inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != inputs:
            raise ValueError(f"{stage} inputs changed. Choose a new output directory")
    else:
        nested.save(manifest, inputs)
    paths = {job: root / ("-".join(map(str, job)) + ".json") for job in jobs}
    pending = [job for job in jobs if not paths[job].exists()]
    print(f"[*] {stage} has {len(pending)} pending of {len(jobs)}", flush=True)
    if pending:
        with ProcessPoolExecutor(workers) as pool:
            futures = {pool.submit(worker, job): job for job in pending}
            for n, future in enumerate(as_completed(futures), len(jobs) - len(pending) + 1):
                job = futures[future]
                row = future.result()
                nested.save(paths[job], row)
                if row["status"] != "ok":
                    print(f"[!] {job} failed, see {paths[job]}", file=sys.stderr, flush=True)
                if n % 10 == 0 or len(jobs) < 40:
                    print(f"[*] {stage} {n}/{len(jobs)}", flush=True)
    runs = [*initial, *(json.loads(path.read_text()) for path in paths.values())]
    nested.save(out / f"{stage}.json", dict(metadata=inputs, runs=runs))
    return runs


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, f"[x] {message}\n")


def main():
    parser = Parser(description=__doc__)
    parser.add_argument("stage", choices=("replay", "synthetic", "pilot", "real"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--data-home")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    stage, out = args.stage, args.out.resolve()
    with run._locked(out / f"{stage}.json", parser):
        if stage in ("replay", "synthetic"):
            info = metadata([Path(cal.__file__), Path(cal.run.__file__), ARCHIVE])
            rows = execute(stage, out, synthetic_jobs(stage), synthetic, args.workers, info)
        else:
            from benchmarks.realdata import families

            info = metadata([Path(families.__file__), nested.ARCHIVE])
            rows = families.run_stage(stage, out, args.workers, args.data_home, info, execute)
        failures = sum(r["status"] != "ok" for r in rows)
        if failures:
            parser.error(f"Preserved {failures} failed runs in {stage}.json")
        print(f"[+] Saved {len(rows)} {stage} runs")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f"[x] {exc}")
