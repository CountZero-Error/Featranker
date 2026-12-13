"""
Ablation curve: refit the voting models on the top-k consensus groups.
"""

import copy
import warnings
from typing import Any, Dict, FrozenSet, List, Optional, Sequence

import numpy as np
import sklearn
from sklearn.base import clone

from .importance import (
    BASELINE_NAME,
    FINGERPRINT_SCHEME,
    REPORT_SCHEMA_VERSION,
    FeatureRanker,
    _check_index,
    _encode_categorical,
    _encode_labels,
    _failure,
    _fingerprint,
    _finite_float,
    _float_target,
    _model_X,
    _read_only,
    _resolve_feature_groups,
    _run_models,
    _score_weights,
    _components,
    _is_int,
    _json_params,
    _param_hashes,
    _params_equal,
    _public_params,
    _labels_fingerprint,
    _resolve_scorer,
    _type_name,
    _validate_X,
    _validate_weights,
    _validate_y,
    _weights_fingerprint,
)
from .report import Report

FAILURE_STAGES = ("fit", "ranking")
# The decades of the default ks: 10, 20, 50, 100, 200, 500, ...
DECADE_MARKS = (1, 2, 5)
LOW_MARKS = (1, 2, 3, 5)


def _default_ks(n_groups: int) -> List[int]:
    """1, 2, 3, 5, 10, 20, 50, 100, ... up to n_groups, plus n_groups."""
    marks = set(LOW_MARKS)
    decade = 10
    while decade <= n_groups:
        marks.update(mark * decade for mark in DECADE_MARKS)
        decade *= 10
    return sorted({k for k in marks if k <= n_groups} | {n_groups})


def _validate_ks(ks: Any, n_groups: int) -> List[int]:
    """The sorted, de-duplicated ks; the default ks for None."""
    if ks is None:
        return _default_ks(n_groups)
    valid = (
        isinstance(ks, (list, tuple, np.ndarray))
        and (not isinstance(ks, np.ndarray) or ks.ndim == 1)
        and len(ks) > 0
        and all(
            _is_int(k) and 1 <= int(k) <= n_groups
            for k in ks
        )
    )
    if not valid:
        raise ValueError(
            f"[!] ks must be a non-empty list of ints from 1 to {n_groups} "
            "(the number of consensus groups)."
        )
    return sorted({int(k) for k in ks})


_THRESHOLD = "columntransformer__sparse_threshold"


def _fit_settings(ranker: FeatureRanker) -> Dict[str, Any]:
    """The preprocessing options of the last fit() (the current attributes if none were recorded)."""
    keys = ("missing", "model_input", "max_categories")
    return {key: (ranker._fit_settings or vars(ranker))[key] for key in keys}


def _legacy_dense(ranker: FeatureRanker, report: Dict[str, Any]) -> FrozenSet[str]:
    """Voters 1.x one-hot coded densely: built-in one-hot pipelines of a pre-2.0 report."""
    if report.get("schema_version") == REPORT_SCHEMA_VERSION or ranker.user_models is not None:
        return frozenset()
    dense = set()
    for name, entry in report["models"].items():
        model = ranker.trained_models.get(name)
        recorded = (entry.get("params") or {}).get(_THRESHOLD, 0)
        if (
            entry["in_consensus"]
            and model is not None
            and _THRESHOLD in _json_params(model)
            and recorded == 0
            and not isinstance(recorded, bool)
        ):
            dense.add(name)
    return frozenset(dense)


def _dense_voters(ranker: FeatureRanker, report: Dict[str, Any]) -> FrozenSet[str]:
    """Voters to refit densely: those the ranker fitted with sparse_threshold 0, and the legacy ones."""
    if ranker.user_models is not None:
        return frozenset()
    fitted = {
        name for name, model in ranker.trained_models.items()
        if _json_params(model).get(_THRESHOLD) == 0
    }
    return _legacy_dense(ranker, report) | fitted


def _voters(ranker: FeatureRanker, report: Dict[str, Any], stacklevel: int = 3) -> List[str]:
    """Names of the voting models; raises when the report cannot be ablated."""
    if not ranker.is_fitted_:
        raise ValueError("[!] Call fit() before ablate().")
    if report.get("evaluation_mode") == "resampled":
        raise ValueError("[!] ablate() needs a held-out report, not a resampled one.")
    voters = [name for name, model in report["models"].items() if model["in_consensus"]]
    if not report["consensus"] or not voters:
        raise ValueError("[!] The report has no consensus ranking, so there is nothing to ablate.")
    if report.get("run", {}).get("task", ranker.task) != ranker.task:
        raise ValueError("[!] The report and ranker have different tasks.")
    groups = report.get("feature_groups")
    if not isinstance(groups, dict):
        raise ValueError("[!] The report must include a feature_groups mapping.")
    resolved = _resolve_feature_groups(ranker.feature_names_, groups)
    order = [row["feature_group"] for row in report["consensus"]]
    if resolved.keys() != groups.keys() or len(order) != len(groups) or set(order) != groups.keys():
        raise ValueError("[!] The report must cover every column and rank every group exactly once.")
    known = (
        set(ranker.user_models)
        if ranker.user_models is not None
        else {name for group in ranker.models[ranker.task].values() for name in group}
    )
    unknown = [name for name in voters if name not in known]
    if unknown:
        raise ValueError(
            f"[!] The report's model '{unknown[0]}' is not one of the ranker's models."
        )
    if set(((report.get("categorical") or {}).get("columns")) or []) != set(ranker.categorical_features_):
        raise ValueError(
            "[!] The ranker coded other categorical columns than the report's; "
            "use the ranker the report was made with."
        )
    if report.get("model_input", "array") != _fit_settings(ranker)["model_input"]:
        raise ValueError(
            "[!] The ranker's model_input is not the report's; use the ranker the report was made with."
        )
    recorded_version = (report.get("provenance") or {}).get("scikit-learn")
    different_version = recorded_version is not None and recorded_version != sklearn.__version__
    changed: List[str] = []
    dense = _legacy_dense(ranker, report)
    for name in voters:
        recorded_class = report["models"][name].get("class")  # older reports have none
        model = ranker.trained_models.get(name)
        if model is None:
            raise ValueError(
                f"[!] The report's model '{name}' was not fitted by the ranker's latest fit(); "
                "use the ranker the report was made with."
            )
        if recorded_class is not None and type(model).__name__ != recorded_class:
            raise ValueError(
                f"[!] The ranker's model '{name}' is a {type(model).__name__}, but the report's "
                f"is a {recorded_class}; use the ranker the report was made with."
            )
        qualified_class = report["models"][name].get("qualified_class")
        if qualified_class is not None and _type_name(model) != qualified_class:
            raise ValueError(
                f"[!] The ranker's model '{name}' is a {_type_name(model)}, "
                f"but the report's is a {qualified_class}."
            )
        components = report["models"][name].get("components")  # older reports have none
        if components is not None and _public_params(components) != _components(model):
            raise ValueError(
                f"[!] The ranker's model '{name}' has other components than the report's; "
                "use the ranker the report was made with."
            )
        recorded = report["models"][name].get("params")  # older reports have none
        hashes = report["models"][name].get("param_hashes")  # reports before 2.0 have none
        if recorded is None and hashes is None:
            continue
        current = {}
        if recorded is not None:
            recorded = _public_params(recorded)
            current = _json_params(model, legacy=report.get("schema_version") != REPORT_SCHEMA_VERSION)
            if ranker.user_models is None and name in {"catboost", "catboost_regressor"}:
                # Older built-ins left file output at CatBoost's default.
                for key in current.keys() - recorded.keys():
                    if key.split("__")[-1] == "allow_writing_files" and current[key] is False:
                        del current[key]
            if name in dense:  # 1.x recorded the dense threshold as 0 (or nothing)
                recorded, current = ({**p, _THRESHOLD: 0} for p in (recorded, current))
        if hashes is not None:  # tagged, so a hash never equals a scalar; one dictionary because a
            # parameter may move between params and param_hashes across scikit-learn versions
            recorded = {**(recorded or {}), **{k: ("hash", v) for k, v in _public_params(hashes).items()}}
            current = {**current, **{k: ("hash", v) for k, v in _param_hashes(model).items()}}
        if different_version:
            # Parameter names differ between scikit-learn versions: compare the shared ones.
            shared = recorded.keys() & current.keys()
            recorded, current = ({k: p[k] for k in shared} for p in (recorded, current))
        if _params_equal(current, recorded):
            continue
        if not different_version:
            raise ValueError(
                f"[!] The ranker's model '{name}' has other parameters than the report's; "
                "use the ranker the report was made with."
            )
        if name not in changed:
            changed.append(name)
    if changed:
        # Another scikit-learn version may change defaults, so this cannot be told from a real change.
        warnings.warn(
            f"The report was made with scikit-learn {recorded_version}, this is "
            f"{sklearn.__version__}, and the parameters both versions have differ for "
            f"{', '.join(repr(n) for n in changed)}; the ablation assumes the same models.",
            UserWarning,
            stacklevel=stacklevel,
        )
    return voters


def _weights_match(weights: Any, n_rows: int, recorded: Optional[str]) -> bool:
    """Whether the weights fingerprint to the report's record (None: no weights)."""
    return _weights_fingerprint(_validate_weights(weights, n_rows)) == recorded


def _check_weights(weights: Any, n_rows: int, recorded: Optional[str], name: str) -> None:
    """Raise when the weights do not fingerprint to the report's record."""
    if not _weights_match(weights, n_rows, recorded):
        raise ValueError(
            f"[!] {name} is not what this report was ranked with "
            "(pass the same weights, or none if the ranking used none)."
        )


def _prepare(
    ranker: FeatureRanker,
    data: tuple[Any, Any, Any, Any],
    report: Dict[str, Any],
    weights: tuple[Any, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """
    Validated training and evaluation arrays, with the inputs checked against the report.

    The last value is whether the evaluation data is the report's ranking holdout.
    """
    X, y, X_eval, y_eval = data
    names = ranker.feature_names_
    categorical = [i for i, name in enumerate(names) if name in ranker.categorical_features_]
    options: Dict[str, Any] = {
        "expected_names": names,
        "allow_nan": _fit_settings(ranker)["missing"] == "impute",
        "categorical": categorical,
    }
    X_values, _ = _validate_X(X, **options)
    _check_index(X, y, "y")
    _check_index(X, weights[0], "sample_weight")
    y_values = _validate_y(y, len(X_values))
    run = report.get("run", {})
    # Reports from before scheme 2 carry no key and were fingerprinted with scheme 1.
    scheme = run.get("fingerprint_scheme", 1)
    if not _is_int(scheme) or scheme not in (1, 2, 3):
        raise ValueError("[!] Unsupported report fingerprint scheme.")
    expected = run.get("train_data_sha256")
    if expected is not None:
        supplied = _fingerprint(names, X_values, y_values, scheme, source=X)
        if supplied != expected:
            raise ValueError("[!] X and y are not the training data this report was ranked from.")
        # The run block leaves the weights key out when there were none.
        expected_weights = run.get("train_weights_sha256")
        _check_weights(weights[0], len(X_values), expected_weights, "sample_weight")
        if ranker.train_data_sha256_ is not None:
            fit_scheme = ranker.fingerprint_scheme_
            if fit_scheme != scheme:
                supplied = _fingerprint(names, X_values, y_values, fit_scheme, source=X)
            if supplied != ranker.train_data_sha256_ or expected_weights != ranker.train_weights_sha256_:
                raise ValueError(
                    "[!] The ranker's latest fit used other training data or weights than the report."
                )
    # No version before 1.21 could subsample training rows, so a missing hash means every row;
    # the ranker must have fit on the same rows (None being every row) in both directions.
    expected_rows = run.get("train_rows_sha256")
    actual_rows = None if ranker.train_rows_ is None else _labels_fingerprint(ranker.train_rows_)
    if actual_rows != expected_rows:
        raise ValueError(
            "[!] This ranker was not fit on the training rows this report was ranked from "
            "(fit it with the same max_samples and random_state)."
        )
    eval_values, _ = _validate_X(X_eval, **options)
    _check_index(X_eval, y_eval, "y_eval")
    _check_index(X_eval, weights[1], "eval_sample_weight")
    y_eval_values = _validate_y(y_eval, len(eval_values))
    if scheme < 3 and any(
        np.any(np.abs(matrix[:, i].astype(float)) >= 2**53)
        for matrix in (X_values, eval_values) for i in range(len(names)) if i not in categorical
    ):
        warnings.warn(
            "Legacy fingerprints cannot distinguish all integer features at or above 2**53. "
            "Refit and rank again for exact comparisons.",
            UserWarning, stacklevel=4,
        )
    same_data = _fingerprint(names, eval_values, y_eval_values, scheme, source=X_eval) == run.get("data_sha256")
    if same_data:  # the report's rows with other weights are refused, not recorded
        _check_weights(
            weights[1], len(eval_values), run.get("weights_sha256"), "eval_sample_weight"
        )
    same_holdout = same_data and _weights_match(
        weights[1], len(eval_values), run.get("weights_sha256")
    )
    return X_values, y_values, eval_values, y_eval_values, same_holdout


def _kept_columns(
    ranker: FeatureRanker, report: Dict[str, Any], k: int
) -> tuple[List[str], List[int]]:
    """The top-k consensus groups, and the positions of their columns in training order."""
    top = [row["feature_group"] for row in report["consensus"][:k]]
    kept = {column for group in top for column in report["feature_groups"][group]}
    return top, [i for i, name in enumerate(ranker.feature_names_) if name in kept]


def _sub_ranker(
    ranker: FeatureRanker, voters: List[str], kept: List[str], dense: FrozenSet[str] = frozenset()
) -> FeatureRanker:
    """An unfitted ranker with the same preprocessing and only the voting models."""
    options: Dict[str, Any] = {
        "task": ranker.task,
        "n_jobs": ranker.n_jobs,
        **_fit_settings(ranker),
        "categorical": [n for n in ranker.categorical_features_ if n in kept] or None,
        "verbose": False,
    }
    if ranker.user_models is not None:
        # Rankers pickled before 1.22 have no fit_models_ entry: refit a clone of the fitted model.
        return FeatureRanker(
            models={
                n: ranker.fit_models_[n]
                if n in ranker.fit_models_
                else clone(ranker.trained_models[n], safe=False)
                for n in voters
            },
            **options,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the original run already warned about init failures
        sub = FeatureRanker(group=ranker.group, **options)
    sub._dense_one_hot = dense
    sub.models = {
        task: {
            group: {
                name: ranker.fit_models_.get(name, model)
                for name, model in models.items()
                if name in voters
            }
            for group, models in groups.items()
        }
        for task, groups in ranker.models.items()
    }
    return sub


def _failure_rows(
    failures: Sequence[Dict[str, Any]], voters: List[str], k: int
) -> List[Dict[str, Any]]:
    return [
        {"model": f["model"], "stage": f["stage"], "message": f["message"], "k": k}
        for f in failures
        if f.get("model") in (*voters, BASELINE_NAME) and f.get("stage") in FAILURE_STAGES
    ]


def _score_refit(
    name: str, model: Any, scorer: Any, X: np.ndarray, y: np.ndarray,
    columns: Optional[List[str]], weights: Optional[np.ndarray],
) -> tuple:
    try:
        score = scorer(model, _model_X(X, columns), _read_only(y), **_score_weights(_read_only(weights)))
        return name, _finite_float(score, "evaluation score"), None
    except Exception as error:
        return name, None, _failure(name, "ranking", error)


def _refit_scores(
    sub: FeatureRanker,
    voters: List[str],
    k: int,
    kept: List[str],
    data: tuple[np.ndarray, np.ndarray, np.ndarray, Any],
    settings: Dict[str, Any],
) -> tuple[Dict[str, Optional[float]], List[Dict[str, Any]], Optional[float]]:
    """
    Fit the sub-ranker and score each voter on every evaluation row; None when it failed.

    The last value is the dummy's score from the same fit, weights, rows and scorer.
    """
    X_train, y_train, X_eval, y_eval = data
    scores: Dict[str, Optional[float]] = {name: None for name in voters}
    try:
        sub.fit(
            X_train, y_train, feature_names=kept, sample_weight=settings["sample_weight"]
        )
    except RuntimeError:  # no model fit
        return scores, _failure_rows(sub.fit_failures_, voters, k), None
    categorical = [i for i, name in enumerate(kept) if name in sub.categorical_features_]
    if categorical:
        X_eval, _ = _encode_categorical(X_eval, categorical, kept, sub.categorical_levels_)
    else:
        X_eval = X_eval.astype(float, copy=False)
    y_eval = (_encode_labels(sub.label_encoder, y_eval) if sub.label_encoder is not None
              else _float_target(y_eval))
    columns = sub._model_columns(kept)
    scorer, weights = settings["scoring"], settings["eval_sample_weight"]
    failures = list(sub.fit_failures_)
    baseline = sub._score_baseline(
        scorer, _model_X(X_eval, columns), _read_only(y_eval), failures, _read_only(weights)
    )
    jobs = [
        (name, model, scorer, X_eval, y_eval, columns, weights)
        for name, model in sub.trained_models.items()
    ]
    for name, score, failure in _run_models(_score_refit, jobs, sub.n_jobs, "[*] Scoring refits", False):
        scores[name] = score
        if failure is not None:
            failures.append(failure)
    return scores, _failure_rows(failures, voters, k), baseline


def _median(scores: Dict[str, Optional[float]]) -> Optional[float]:
    present = [score for score in scores.values() if score is not None]
    if not present:
        return None
    ordered = sorted(present)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    low, high = float(ordered[mid - 1]), float(ordered[mid])
    with np.errstate(over="ignore"):
        total = low + high
    # Halving first keeps a+b from overflowing; it would lose subnormals.
    return total / 2 if np.isfinite(total) else low / 2 + high / 2


def _paired_models(voters: List[str], curve: List[Dict[str, Any]]) -> List[str]:
    """The voters with a score at every k, in report order."""
    return [name for name in voters if all(row["scores"][name] is not None for row in curve)]


def _warn_if_old_report(report: Dict[str, Any], stacklevel: int) -> None:
    """Warn when the report's schema_version is not the current one."""
    if report.get("schema_version") != REPORT_SCHEMA_VERSION:
        warnings.warn(
            f"This report's schema_version is not {REPORT_SCHEMA_VERSION}; "
            "the ablated copy may not validate against report.schema.json.",
            UserWarning,
            stacklevel=stacklevel,
        )


def ablate(
    ranker: FeatureRanker,
    X: Any,
    y: Any,
    X_eval: Any,
    y_eval: Any,
    report: Dict[str, Any],
    *,
    ks: Optional[Sequence[int]] = None,
    scoring: Any = None,
    sample_weight: Any = None,
    eval_sample_weight: Any = None,
    _stacklevel: int = 3,  # private: FeatureRanker.ablate passes one more
) -> Report:
    """A copy of report with an "ablation" block; see FeatureRanker.ablate()."""
    if report.get("kind") == "featranker_summary":
        raise ValueError("[!] ablate() needs the raw report. A shared summary omits model and data checks.")
    _warn_if_old_report(report, _stacklevel)
    voters = _voters(ranker, report, _stacklevel)
    n_groups = len(report["consensus"])
    ks = _validate_ks(ks, n_groups)
    scoring = report["scoring"] if scoring is None else scoring
    scorer, scoring_name = _resolve_scorer(scoring)
    X_values, y_values, eval_values, y_eval_values, same_holdout = _prepare(
        ranker, (X, y, X_eval, y_eval), report, (sample_weight, eval_sample_weight)
    )
    train_weight = sample_weight
    if ranker.train_rows_ is not None:
        # The ranker fit on a training subsample (checked above against all rows):
        # refit on the same rows, so the curve compares like with like.
        rows = ranker.train_rows_
        train_weight = _validate_weights(sample_weight, len(X_values))
        train_weight = None if train_weight is None else train_weight[rows]
        X_values, y_values = X_values[rows], y_values[rows]
    settings = {
        "scoring": scorer,
        "sample_weight": train_weight,
        "eval_sample_weight": _validate_weights(eval_sample_weight, len(eval_values)),
    }
    dense = _dense_voters(ranker, report)
    curve: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    baseline_score: Optional[float] = None
    for k in ks:
        top, positions = _kept_columns(ranker, report, k)
        kept = [ranker.feature_names_[i] for i in positions]
        data = (X_values[:, positions], y_values, eval_values[:, positions], y_eval_values)
        scores, k_failures, k_baseline = _refit_scores(
            _sub_ranker(ranker, voters, kept, dense), voters, k, kept, data, settings
        )
        curve.append({
            "k": k,
            "feature_groups": top,
            "n_features": len(positions),
            "scores": scores,
            "baseline_score": k_baseline,
            "median_score": _median(scores),
            "n_models_scored": sum(score is not None for score in scores.values()),
        })
        failures.extend(k_failures)
        if baseline_score is None:  # retain the first available score for older readers
            baseline_score = k_baseline
    if all(row["baseline_score"] == baseline_score for row in curve):
        for row in curve:
            del row["baseline_score"]
    paired = _paired_models(voters, curve)
    for row in curve:
        row["paired_median_score"] = _median({name: row["scores"][name] for name in paired})
    result = copy.deepcopy(report)
    for entry in result["models"].values():
        for key in ("params", "param_hashes", "components"):
            if entry.get(key) is not None:
                entry[key] = _public_params(entry[key])
    result["ablation"] = {
        "scoring": scoring_name,
        "models": voters,
        "baseline_score": baseline_score,
        "n_groups": n_groups,
        "fingerprint_scheme": FINGERPRINT_SCHEME,
        "data_sha256": _fingerprint(ranker.feature_names_, eval_values, y_eval_values, source=X_eval),
        "weights_sha256": _weights_fingerprint(
            _validate_weights(eval_sample_weight, len(eval_values))
        ),
        "n_eval_rows": len(eval_values),
        "same_holdout": same_holdout,
        "paired_models": paired,
        "curve": curve,
        "failures": failures,
    }
    return Report(result)
