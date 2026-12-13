"""Paired nested validation for independent numeric rows. Run from the checkout."""

import sys
from time import perf_counter

import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import get_scorer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from featranker import ConsensusSelector


def choose_k(deltas, tolerance):
    """Smallest k whose mean paired loss is acceptable, requiring complete pairs."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    for k in sorted(deltas):
        if deltas[k] and None not in deltas[k] and np.mean(deltas[k]) >= -tolerance - 1e-12:
            return k
    return None  # retain every feature


def compare(X, y, *, task, ks, tolerance, seed=0, feature_groups=None):
    """One result per outer fold. The tolerance is in units of the chosen scorer."""
    scoring = {"reg": "r2", "clf": "balanced_accuracy"}[task]
    scorer = get_scorer(scoring)
    splitter = StratifiedKFold if task == "clf" else KFold
    cv = splitter(3, shuffle=True, random_state=seed)
    estimator = LogisticRegression(max_iter=2000, random_state=seed) if task == "clf" else Ridge()
    model = make_pipeline(StandardScaler(), estimator)
    n_groups = X.shape[1] - sum(len(cols) - 1 for cols in (feature_groups or {}).values())
    ks = sorted(set(ks))
    if not ks or any(not 1 <= k < n_groups for k in ks):
        raise ValueError("choose at least one k smaller than the total group count")

    def evaluate(k, train, test, stage):
        try:
            x_train, x_test = X[train], X[test]
            if k is not None:
                # k also controls the stability tie-break. Fit it inside each split.
                selector = ConsensusSelector(
                    task, scoring, k=k, models={"linear": model}, cv=3, n_repeats=2,
                    random_state=seed, feature_groups=feature_groups,
                ).fit(x_train, y[train])
                if selector.report_["failures"] or len(selector.selected_groups_) != k:
                    raise ValueError(f"Incomplete ranking at k={k} {selector.report_['failures']}")
                x_train, x_test = selector.transform(x_train), selector.transform(x_test)
            fitted = clone(model).fit(x_train, y[train])
            score = float(scorer(fitted, x_test, y[test]))
            if not np.isfinite(score):
                raise ValueError("non-finite score")
            return score, x_train.shape[1]
        except Exception as exc:
            failures.append(f"{stage} k={k} {type(exc).__name__} {exc}")
            return None, None

    rows = []
    for fold, (train, test) in enumerate(cv.split(X, y)):
        start = perf_counter()
        failures = []
        deltas = {k: [] for k in ks}
        for inner, (a, b) in enumerate(cv.split(X[train], y[train])):
            args = (train[a], train[b], f"inner {inner}")
            full, _ = evaluate(None, *args)
            for k in ks:
                score, _ = evaluate(k, *args)
                deltas[k].append(None if full is None or score is None else score - full)

        chosen = choose_k(deltas, tolerance)
        full, width = evaluate(None, train, test, "outer")
        score, columns = (full, width) if chosen is None else evaluate(chosen, train, test, "outer")
        rows.append(dict(
            fold=fold, k=chosen, groups=n_groups if chosen is None else chosen,
            columns=columns, selected=score, full=full, inner_deltas=deltas,
            delta=None if full is None or score is None else score - full,
            seconds=perf_counter() - start, failures=failures,
        ))
    return rows


def main():
    for name, task, data in (
        ("Diabetes (R²)", "reg", load_diabetes(scaled=False)),
        ("Breast cancer (balanced accuracy)", "clf", load_breast_cancer()),
    ):
        # Illustrative only. Decide the acceptable loss before looking at outer scores.
        rows = compare(data.data, data.target, task=task, ks=(1, 2, 3, 5), tolerance=0.01)
        print(f"[*] {name}, allowed mean loss 0.01")
        for row in rows:
            means = {
                k: round(float(np.mean(ds)), 4) if None not in ds else None
                for k, ds in row["inner_deltas"].items()
            }
            print(f"[*] Fold {row['fold'] + 1}, inner mean deltas by group count {means}")
            choice = "all" if row["k"] is None else f"k={row['k']}"
            scores = "incomplete pair" if row["delta"] is None else (
                f"selected {row['selected']:.4f}, all {row['full']:.4f}, delta {row['delta']:+.4f}"
            )
            print(f"[*] {choice} ({row['groups']} groups, {row['columns']} columns), "
                  f"{scores}, {row['seconds']:.2f} s")
            for failure in row["failures"]:
                print(f"[!] {' '.join(failure.splitlines())}", file=sys.stderr)
        paired = [row["delta"] for row in rows if row["delta"] is not None]
        if len(paired) == len(rows):
            print(f"[+] {name} mean paired delta {np.mean(paired):+.4f}, SD {np.std(paired):.4f}")
        else:
            print(f"[-] {name} incomplete outer pairs ({len(paired)}/{len(rows)}), mean omitted")


if __name__ == "__main__":
    main()
