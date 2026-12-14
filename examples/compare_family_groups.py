"""Compare flagged groups on independent numeric rows. Run from the checkout."""

import sys

import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from featranker import ConsensusSelector


def subsets(train, target, feature_groups, seed):
    """Freeze the two subsets from one ranking, before examining test rows."""
    selector = ConsensusSelector(
        "clf", "balanced_accuracy", group="fast", min_shadow_share=.5, shadow_mode="joint",
        cv=3, n_repeats=3, random_state=seed, shadow_seed=seed, n_jobs=1,
        feature_groups=feature_groups,
    ).fit(train, target)
    report = selector.report_
    if (report["failures"] or len(report["splits"]) != report["n_splits"]
            or any(not s["report"]["consensus"] for s in report["splits"])):
        raise ValueError(f"Incomplete ranking {report['failures']}")

    flagged = next((list(f["evidence"]["groups"]) for f in report.summary()
                    if f["code"] == "family_disagreement"), [])
    # The selector names array columns x0, x1, ... . Include every member of a flagged group.
    extra = {name for group in flagged for name in report["feature_groups"][group]}
    share = selector.get_support(indices=True).tolist()
    plus = sorted(set(share) | {i for i in range(train.shape[1]) if f"x{i}" in extra})
    return share, plus, flagged


def score(model, train, target, test, heldout):
    fitted = clone(model).fit(train, target)
    return float(balanced_accuracy_score(heldout, fitted.predict(test)))


def compare(X, y, *, feature_groups=None, seed=0):
    """Return three paired test folds. A missing score stays missing."""
    X, y = np.asarray(X), np.asarray(y)
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)),
        "histogram": HistGradientBoostingClassifier(random_state=seed),
    }
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    rows = []
    for fold, (train, test) in enumerate(cv.split(X, y), 1):
        failures = []
        columns = {"all": list(range(X.shape[1]))}
        flagged = None
        try:
            share, plus, flagged = subsets(X[train], y[train], feature_groups, seed)
            columns.update(share=share, plus=plus)
        except Exception as exc:
            failures.append(f"Ranking failed ({exc})")

        scores = {name: dict.fromkeys(("all", "share", "plus")) for name in models}
        for arm, cols in columns.items():
            if not cols:
                failures.append(f"No columns in {arm}")
                continue
            fit_x, test_x = X[np.ix_(train, cols)], X[np.ix_(test, cols)]
            for name, model in models.items():
                if arm == "plus" and cols == columns["share"]:
                    scores[name][arm] = scores[name]["share"]
                    continue
                try:
                    value = score(model, fit_x, y[train], test_x, y[test])
                    if not np.isfinite(value):
                        raise ValueError("non-finite score")
                    scores[name][arm] = value
                except Exception as exc:
                    failures.append(f"{name} {arm} failed ({exc})")
        rows.append(dict(fold=fold, flagged=flagged, columns=columns, scores=scores, failures=failures))
    return rows


def show(rows):
    print("[*] Balanced accuracy. Added effect = share plus flagged groups minus share alone.")
    deltas = {name: [] for name in rows[0]["scores"]}
    for row in rows:
        fold = row["fold"]
        sizes = ", ".join(f"{arm} {len(cols)}" for arm, cols in row["columns"].items())
        flags = "unavailable" if row["flagged"] is None else ", ".join(row["flagged"]) or "none"
        print(f"[*] Fold {fold} columns ({sizes}), flagged groups {flags}")
        for error in row["failures"]:
            print(f"[!] Fold {fold} {' '.join(error.splitlines())}", file=sys.stderr)
        for name, values in row["scores"].items():
            scores = ", ".join(f"{k} {v:.4f}" if v is not None else f"{k} missing" for k, v in values.items())
            effect = "incomplete"
            if values["share"] is not None and values["plus"] is not None:
                delta = values["plus"] - values["share"]
                deltas[name].append(delta)
                effect = f"{delta:+.4f}"
            print(f"[*] {name} {scores}, added effect {effect}")
    for name, pairs in deltas.items():
        if len(pairs) == len(rows):
            print(f"[+] {name} mean added effect {np.mean(pairs):+.4f}")
        else:
            print(f"[-] {name} incomplete comparison ({len(pairs)}/{len(rows)} pairs), mean omitted")


if __name__ == "__main__":
    show(compare(*load_breast_cancer(return_X_y=True)))
