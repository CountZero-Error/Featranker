"""
Command-line interface: rank features from separate train and evaluation CSVs.
"""

import argparse
import csv
import errno
import json
import math
import os
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml

from .ablation import _validate_ks
from .evidence import _check_threshold, auto_groups, auto_groups_record
from .importance import (
    FeatureRanker,
    N_REPEATS_MESSAGE,
    _float_target,
    _is_positive_int,
    _resolve_feature_groups,
    _resolve_max_samples,
    _sample_rows,
    _validate_max_categories,
    _validate_n_jobs,
    _validate_weights,
    _validate_y,
    _resolve_scorers,
    _seed,
)


def _output_path(text: str) -> Path:
    """The --output value as a Path; only the raw text '-' is refused (Path('./-') collapses to it)."""
    if text == "-":
        raise argparse.ArgumentTypeError(
            "--output '-' is not supported (it would write a file named '-.json'); give a file name"
        )
    return Path(text)


def _read_csv(path: Path, target: str) -> tuple[List[str], List[tuple[int, List[str]]]]:
    """The validated header and the non-blank (row number, cells) rows of a CSV file."""
    # utf-8-sig drops the BOM that Excel "CSV UTF-8" exports prepend.
    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.reader(csv_file)
        try:
            header = [name.strip() for name in next(reader)]
            rows = [
                (row_number, row)
                for row_number, row in enumerate(reader, start=2)
                if row
            ]
        except StopIteration as error:
            raise ValueError(f"[!] CSV '{path}' is empty.") from error
        except csv.Error as error:
            raise ValueError(f"[!] CSV '{path}', line {reader.line_num}: {error}") from error

    if any(not name for name in header):
        raise ValueError("[!] CSV column names must be non-empty.")
    if len(set(header)) != len(header):
        raise ValueError("[!] CSV column names must be unique.")
    if target not in header:
        raise ValueError(f"[!] Target column '{target}' was not found in '{path}'.")
    if len(header) == 1:
        raise ValueError("[!] CSV must contain at least one feature column.")
    if not rows:
        raise ValueError(f"[!] CSV '{path}' must contain at least one data row.")
    return header, rows


def _is_number(cell: str) -> bool:
    try:
        float(cell)
    except ValueError:
        return False
    return True


def _infer_categorical(path: Path, target: str) -> List[str]:
    """Feature columns with a non-blank cell that is not a number."""
    header, rows = _read_csv(path, target)
    return [
        name
        for index, name in enumerate(header)
        if name != target
        and any(len(row) == len(header) and row[index].strip() and not _is_number(row[index])
                for _, row in rows)
    ]


def _check_drop_clash(name: str, target: str, weight: Optional[str]) -> None:
    if name == target:
        raise ValueError(f"[!] --drop names the target column '{name}'.")
    if name == weight:
        raise ValueError(f"[!] --drop names the --sample-weight column '{name}'.")


def _check_drop(
    header: List[str], target: str, weight: Optional[str], drop: Sequence[str], path: Path
) -> None:
    for name in drop:
        if name not in header:
            raise ValueError(f"[!] --drop names unknown column '{name}' in '{path}'.")
        _check_drop_clash(name, target, weight)


def _load_csv(
    path: Path,
    target: str,
    allow_nan: bool = False,
    categorical: Optional[List[str]] = None,
    weight: Optional[str] = None,
    drop: Sequence[str] = (),
) -> tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load a numeric feature matrix and target column from a CSV file.

    With allow_nan, an empty feature cell is NaN (infinite values still raise).
    Columns named in categorical stay text (an empty cell is None, a missing
    level) and the matrix is then an object array. The weight column is not a
    feature (see _load_weights), and neither are the columns named in drop.
    """
    header, rows = _read_csv(path, target)
    _check_drop(header, target, weight, drop, path)
    text = set(categorical or [])
    unknown = sorted(text - set(header))
    if unknown:
        raise ValueError(f"[!] categorical names unknown column '{unknown[0]}' in '{path}'.")
    target_index = header.index(target)
    feature_indices = [
        index for index in range(len(header))
        if index != target_index and header[index] != weight and header[index] not in drop
    ]
    if drop and not feature_indices:
        raise ValueError("[!] --drop removed every feature column.")
    features: List[List[Any]] = []
    targets: List[str] = []
    for row_number, row in rows:
        if len(row) != len(header):
            raise ValueError(
                f"[!] CSV row {row_number} has {len(row)} columns; "
                f"expected {len(header)}."
            )
        try:
            row_values: List[Any] = [
                (row[index].strip() or None) if header[index] in text
                else math.nan if allow_nan and not row[index].strip()
                else float(row[index])
                for index in feature_indices
            ]
        except ValueError as error:
            blank = any(not row[index].strip() for index in feature_indices)
            hint = "; use --missing impute to read empty cells as missing" if blank else ""
            raise ValueError(
                f"[!] CSV feature values must be numeric (row {row_number}){hint}."
            ) from error
        numeric_values = [
            value for index, value in zip(feature_indices, row_values)
            if header[index] not in text
        ]
        if allow_nan:
            if any(math.isinf(value) for value in numeric_values):
                raise ValueError(
                    f"[!] CSV feature values must not be infinite (row {row_number})."
                )
        elif not all(math.isfinite(value) for value in numeric_values):
            hint = (
                ", or use --missing impute"
                if any(math.isnan(value) for value in numeric_values)
                else ""
            )
            raise ValueError(
                f"[!] CSV feature values must be finite (row {row_number}); "
                f"impute or drop missing values first{hint}."
            )
        features.append(row_values)
        targets.append(row[target_index])

    if any(value == "" for value in targets):
        raise ValueError("[!] Target values must be non-empty.")
    # Raw strings: FeatureRanker types the target by task, so train and eval
    # labels stay comparable even when only one file looks numeric.
    return (
        np.asarray(features, dtype=object if text else float),
        np.asarray(targets),
        [header[index] for index in feature_indices],
    )


def _load_weights(path: Path, target: str, column: str) -> np.ndarray:
    """The sample-weight column of a CSV file (rows were checked by _load_csv)."""
    header, rows = _read_csv(path, target)
    if column == target or column not in header:
        raise ValueError(f"[!] Weight column '{column}' was not found in '{path}'.")
    index = header.index(column)
    try:
        return np.array([float(row[index]) for _, row in rows])
    except ValueError as error:
        raise ValueError(f"[!] CSV weight values must be numeric in '{path}'.") from error


def _max_samples(text: str) -> Any:
    """'50' is 50 rows; '0.5' is half the rows."""
    try:
        return float(text) if "." in text else int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid max-samples value: {text!r}") from None


def _max_train_samples(text: str) -> Any:
    """As --max-samples, for the training rows."""
    try:
        return _max_samples(text)
    except argparse.ArgumentTypeError:
        raise argparse.ArgumentTypeError(f"invalid max-train-samples value: {text!r}") from None


def _ablate_ks(text: str) -> List[int]:
    """'1,2,5' is [1, 2, 5]; every entry must be a positive int."""
    try:
        ks = [int(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid ablate-ks value: {text!r}") from None
    if any(k < 1 for k in ks):
        raise argparse.ArgumentTypeError(f"ablate-ks must be positive ints, got {text!r}")
    return ks


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fit feature-ranking models on explicit training data and rank "
            "features on separate evaluation data."
        )
    )
    parser.add_argument(
        "--task",
        choices=["clf", "reg"],
        required=True,
        help="Task type: 'clf' for classification, 'reg' for regression.",
    )
    parser.add_argument(
        "--train-data",
        type=Path,
        required=True,
        help="CSV containing training features and target.",
    )
    parser.add_argument(
        "--eval-data",
        type=Path,
        required=True,
        help="CSV containing held-out evaluation features and target.",
    )
    parser.add_argument(
        "--target",
        required=True,
        help="Name of the target column in both CSV files.",
    )
    parser.add_argument(
        "--scoring",
        required=True,
        help=(
            "Scikit-learn scorer name, such as neg_mean_absolute_error, or "
            "several separated by commas (the first is primary)."
        ),
    )
    parser.add_argument(
        "--feature-groups",
        default=None,
        help=(
            "Optional YAML mapping of feature-group names to column names, or "
            "'auto' to group correlated training columns (a file named 'auto' "
            "needs './auto')."
        ),
    )
    parser.add_argument(
        "--auto-groups-threshold",
        type=float,
        default=0.7,
        help=(
            "With --feature-groups auto, group columns whose |Spearman rho| is "
            "at least this (default: 0.7)."
        ),
    )
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=10,
        help="Number of permutation repeats per feature group (default: 10).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
        help="Optional random seed for reproducible permutations.",
    )
    parser.add_argument(
        "--max-samples",
        type=_max_samples,
        default=None,
        help=(
            "Score on a random subsample of the evaluation rows: an int (rows) "
            "or a float with a decimal point in (0, 1] (share of rows)."
        ),
    )
    parser.add_argument(
        "--max-train-samples",
        type=_max_train_samples,
        default=None,
        help=(
            "Fit the models on a random subsample of the training rows: an int "
            "(rows) or a float with a decimal point in (0, 1] (share of rows). "
            "Drawn with --random-state."
        ),
    )
    parser.add_argument(
        "--max-categories",
        type=int,
        default=None,
        help=(
            "Keep at most this many one-hot columns (at least 2) per categorical "
            "column in the linear models; rarer levels share one column."
        ),
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="Parallel workers over models (default: sequential; -1 uses all cores).",
    )
    parser.add_argument(
        "--group",
        choices=["linear", "tree", "all", "fast"],
        default="all",
        help=(
            "Built-in model group: 'linear' (linear, discriminant, naive Bayes "
            "and kernel models), "
            "'tree' (tree/ensemble models only), 'all' (both), or "
            "'fast' (one representative per model family)."
        ),
    )
    parser.add_argument(
        "--evidence",
        action="store_true",
        help=(
            "Add mechanism evidence to the report: train score, overfit gap, "
            "correlated groups, and SHAP when the shap package is installed."
        ),
    )
    parser.add_argument(
        "--missing",
        choices=["error", "impute"],
        default="error",
        help=(
            "Missing feature values (empty CSV cells): 'error' rejects them "
            "(default); 'impute' gives every built-in model a median imputer "
            "fit on training data only."
        ),
    )
    parser.add_argument(
        "--categorical",
        default=None,
        help=(
            "Text feature columns: 'auto' (columns with non-numeric cells in the "
            "training CSV) or comma-separated column names. Levels are learned "
            "from the training rows only; an empty cell is a missing level."
        ),
    )
    parser.add_argument(
        "--sample-weight",
        default=None,
        metavar="COLUMN",
        help=(
            "Weight column present in both CSV files: used as sample weights "
            "for fitting and scoring, and not ranked as a feature."
        ),
    )
    parser.add_argument(
        "--drop",
        default=None,
        metavar="COLUMNS",
        help=(
            "Comma-separated columns to remove from both CSV files before "
            "features are read, such as an ID or timestamp column."
        ),
    )
    parser.add_argument(
        "--ablate",
        action="store_true",
        help=(
            "Add an ablation curve to the report: refit the voting models on the "
            "top-k consensus groups and score them on the evaluation data."
        ),
    )
    parser.add_argument(
        "--ablate-ks",
        type=_ablate_ks,
        default=None,
        metavar="KS",
        help="With --ablate, comma-separated k values, such as 1,2,5 (default: 1, 2, 3, 5, 10, ...).",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show estimated fits, scoring passes and matrix sizes without fitting or writing a report.",
    )
    parser.add_argument(
        "--timings",
        nargs=2, type=float, metavar=("FIT_SECONDS", "PASS_SECONDS"),
        help="With --preview, estimate serial work from measured seconds per fit and scoring pass.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Hide progress bars (warnings and errors are still shown).",
    )
    parser.add_argument(
        "--output",
        type=_output_path,
        default=None,
        help=(
            "Write results as JSON to this file path. "
            "A .json extension is appended automatically if missing. "
            "When omitted, results are printed to stdout."
        ),
    )
    return parser


class _GroupLoader(yaml.SafeLoader):
    def construct_mapping(self, node: Any, deep: bool = False) -> dict:
        self.flatten_mapping(node)
        seen = set()
        for key, _ in node.value:
            name = self.construct_object(key)
            if isinstance(name, str):
                if name in seen:
                    raise ValueError(
                        f"[!] Duplicate feature group '{name}' at line {key.start_mark.line + 1}."
                    )
                seen.add(name)
        return super().construct_mapping(node, deep)


def _load_feature_groups(path: Optional[str]) -> Optional[Dict[str, List[str]]]:
    if path is None:
        return None
    with Path(path).open("r", encoding="utf-8") as group_file:
        feature_groups = yaml.load(group_file, Loader=_GroupLoader)
    if not isinstance(feature_groups, dict):
        raise ValueError("[!] Feature groups YAML must contain a mapping.")
    return feature_groups


def _drop_names(args: argparse.Namespace) -> List[str]:
    if args.drop is None:
        return []
    names = [name.strip() for name in args.drop.split(",")]
    if not all(names):
        raise ValueError("[!] --drop needs comma-separated column names.")
    return names


def _check_groups_keep_dropped_out(
    feature_groups: Optional[Dict[str, List[str]]], drop: Sequence[str]
) -> None:
    """A dropped column cannot be a member of a --feature-groups group."""
    for members in (feature_groups or {}).values():
        if not isinstance(members, list):
            continue  # _resolve_feature_groups names the malformed group
        clash = [name for name in members if name in drop]
        if clash:
            raise ValueError(f"[!] '{clash[0]}' is given to both --drop and --feature-groups.")


def _categorical_names(args: argparse.Namespace) -> List[str]:
    """The --categorical column names; "auto" is read off the training CSV."""
    dropped = _drop_names(args)
    if args.categorical is None:
        return []
    if args.categorical.strip() == "auto":
        inferred = _infer_categorical(args.train_data, args.target)
        return [name for name in inferred if name not in dropped and name != args.sample_weight]
    names = [name.strip() for name in args.categorical.split(",")]
    if not all(names):
        raise ValueError("[!] --categorical needs 'auto' or comma-separated column names.")
    clash = [name for name in names if name in dropped]
    if clash:
        raise ValueError(f"[!] '{clash[0]}' is given to both --drop and --categorical.")
    return names


def _scoring_names(args: argparse.Namespace) -> List[str]:
    names = [name.strip() for name in args.scoring.split(",")]
    if not all(names):
        raise ValueError("[!] --scoring has an empty scorer name.")
    return names


def _check_weight_not_categorical(args: argparse.Namespace, categorical: Sequence[str]) -> None:
    if args.sample_weight is not None and args.sample_weight in categorical:
        raise ValueError(
            f"[!] '{args.sample_weight}' is given to both --sample-weight and --categorical."
        )


def _check_name_clashes(args: argparse.Namespace) -> List[str]:
    """Column-name clashes between the options (--categorical auto is read from the file later)."""
    drop = _drop_names(args)
    for name in drop:
        _check_drop_clash(name, args.target, args.sample_weight)
    if args.categorical is not None and args.categorical.strip() == "auto":
        return drop
    categorical = _categorical_names(args)
    if args.target in categorical:
        raise ValueError(f"[!] --categorical names the target column '{args.target}'.")
    _check_weight_not_categorical(args, categorical)
    return drop


def _load_cli_inputs(args: argparse.Namespace) -> Dict[str, Any]:
    """Load the CSV files and validate options before any model is fit."""
    allow_nan = args.missing == "impute"
    drop = _check_name_clashes(args)
    categorical = _categorical_names(args)
    _check_weight_not_categorical(args, categorical)
    X_train, y_train, feature_names = _load_csv(
        args.train_data, args.target, allow_nan, categorical, args.sample_weight, drop
    )
    X_eval, y_eval, eval_names = _load_csv(
        args.eval_data, args.target, allow_nan, categorical, args.sample_weight, drop
    )
    # Only when given, so a ranker without the option still works here.
    train_weight: Dict[str, Any] = {}
    eval_weight: Dict[str, Any] = {}
    if args.sample_weight is not None:
        train_weight["sample_weight"] = _load_weights(
            args.train_data, args.target, args.sample_weight
        )
        eval_weight["sample_weight"] = _load_weights(
            args.eval_data, args.target, args.sample_weight
        )
    if eval_names != feature_names:
        raise ValueError(
            "[!] Evaluation feature names and order must match training data."
        )
    if args.task == "reg":
        y_train, y_eval = _float_target(y_train), _float_target(y_eval)
    if args.feature_groups == "auto":
        feature_groups: Optional[Dict[str, List[str]]] = auto_groups(
            X_train,
            threshold=args.auto_groups_threshold,
            feature_names=feature_names,
            categorical=categorical or None,
        )
    else:
        feature_groups = _load_feature_groups(args.feature_groups)
        _check_groups_keep_dropped_out(feature_groups, drop)
    n_groups = len(_resolve_feature_groups(feature_names, feature_groups))
    if args.ablate_ks is not None and max(args.ablate_ks) > n_groups:
        raise ValueError(
            f"[!] --ablate-ks has {max(args.ablate_ks)}, but there are only "
            f"{n_groups} feature groups."
        )
    return {
        "train": (X_train, y_train, feature_names),
        "eval": (X_eval, y_eval),
        "feature_groups": feature_groups,
        "n_groups": n_groups,
        "categorical": categorical,
        "train_weight": train_weight,
        "eval_weight": eval_weight,
        "max_samples": args.max_samples,
    }


def _preview(args: argparse.Namespace, inputs: Dict[str, Any], ranker: FeatureRanker) -> None:
    """Count planned scorer evaluations, including the dummy, without predicting."""
    train, target, columns = inputs["train"]
    evaluation, labels = inputs["eval"]
    groups = inputs["n_groups"]
    if not groups:
        raise ValueError("[!] At least one feature column is required.")
    models = sorted({name for group in ranker.models[args.task].values() for name in group})
    if not models:
        raise ValueError("[!] No candidate models initialized.")

    def sample_size(y: np.ndarray, cap: Any, training: bool) -> int:
        n = len(y)
        _validate_y(y, n)
        weights = _validate_weights(
            inputs["train_weight" if training else "eval_weight"].get("sample_weight"), n
        )
        size = n if cap is None else _resolve_max_samples(cap, n)
        check_classes = training and args.task == "clf"
        if size < n and args.random_state is not None and (weights is not None or check_classes):
            rows = _sample_rows(n, size, args.random_state, None, weights, training=training)
            if check_classes and len(np.unique(y[rows])) != len(np.unique(y)):
                raise ValueError("[!] The training sample misses classes. Increase --max-train-samples.")
        return size

    fitted = sample_size(target, args.max_train_samples, True)
    scored = sample_size(labels, args.max_samples, False)
    if args.task == "clf":
        classes = np.unique(target)
        if len(classes) > fitted or not np.isin(labels, classes).all():
            raise ValueError("[!] Training rows must cover all classes used for scoring.")

    count, metrics = len(models), len(_scoring_names(args))
    fits = count + 1
    passes = metrics * (fits + count * groups * args.n_repeats) + count * int(args.evidence)
    extra = fits * len(_validate_ks(args.ablate_ks, groups)) if args.ablate else 0
    row_bytes = len(columns) * np.dtype(float).itemsize
    if args.timings:
        per_fit, per_pass = args.timings
        seconds = fits * per_fit + passes * per_pass
        total = seconds + extra * (per_fit + per_pass)
        if not math.isfinite(total):
            raise ValueError("[!] Estimated time exceeds the supported range.")

    print(f"[*] Preview only. Candidate models ({count}) {', '.join(models)}")
    print(f"[*] 1 held-out split, {len(columns)} column{'s' if len(columns) != 1 else ''}, "
          f"{groups} group{'s' if groups != 1 else ''}, 0 shadow groups, "
          f"{args.n_repeats} repeat{'s' if args.n_repeats != 1 else ''}, "
          f"{metrics} scorer{'s' if metrics != 1 else ''}")
    print(f"[*] {fitted}/{len(train)} training rows, {scored}/{len(evaluation)} evaluation rows")
    if args.random_state is None and (fitted < len(train) or scored < len(evaluation)):
        print("[*] Unseeded sample. Actual rows, class coverage and sampled weights can vary.")
    print(f"[*] Ranking with dummy and successful candidates: {fits} fits, {passes} scoring passes")
    if extra:
        print(f"[*] Ablation if all candidates vote: up to {extra} extra fits and "
              f"{extra} extra scoring passes on all {len(evaluation)} evaluation rows")
    print(f"[*] Input arrays: training {train.nbytes} bytes, evaluation {evaluation.nbytes} bytes")
    print(f"[*] Float64 matrices: fit {fitted * row_bytes} bytes, shared scoring {scored * row_bytes} bytes, "
          f"permutation scratch {scored * row_bytes} bytes per active model")
    if args.timings:
        print(f"[*] Estimated serial time: {seconds:g} s for ranking at {per_fit:g} s/fit "
              f"and {per_pass:g} s/pass")
        if extra:
            print(f"[*] Estimated serial time with all voters and ablation: {total:g} s")
    else:
        print("[*] Supply --timings FIT_SECONDS PASS_SECONDS to estimate serial time.")
    print("[*] Matrix sizes are not additive or peak memory. Estimators, encoding, parallelism, "
          "prediction sharing and SHAP can change actual costs.")


def _run_ranking(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    inputs = _load_cli_inputs(args)
    ranker = FeatureRanker(
        task=args.task,
        group=args.group,
        n_jobs=args.n_jobs,
        verbose=not (args.quiet or args.preview),
        evidence=args.evidence,
        missing=args.missing,
        # Only when given, so a ranker without the option still works here.
        **({"categorical": inputs["categorical"]} if inputs["categorical"] else {}),
        **({} if args.max_categories is None else {"max_categories": args.max_categories}),
    )
    if args.preview:
        _preview(args, inputs, ranker)
        return None
    train_sample: Dict[str, Any] = (
        {}
        if args.max_train_samples is None
        else {"max_samples": args.max_train_samples, "random_state": args.random_state}
    )
    X_train, y_train, feature_names = inputs["train"]
    ranker.fit(
        X_train, y_train, feature_names=feature_names, **inputs["train_weight"], **train_sample
    )
    # Only when given, so a ranker without the option still works here.
    max_samples: Dict[str, Any] = (
        {} if inputs["max_samples"] is None else {"max_samples": inputs["max_samples"]}
    )
    names = _scoring_names(args)
    scoring = names[0] if len(names) == 1 else names
    report = ranker.rank_features(
        *inputs["eval"],
        **{**inputs["eval_weight"], **max_samples},
        scoring=scoring,
        feature_groups=inputs["feature_groups"],
        n_repeats=args.n_repeats,
        random_state=args.random_state,
    )
    if args.feature_groups == "auto":
        report["run"]["auto_groups"] = auto_groups_record(args.auto_groups_threshold)
    if args.ablate and not report["consensus"]:
        print(
            "[!] No model beat the dummy baseline, so there is nothing to ablate; "
            "the report is written without an ablation block.",
            file=sys.stderr,
        )
    elif args.ablate:
        X_train, y_train, _ = inputs["train"]
        X_eval, y_eval = inputs["eval"]
        report = ranker.ablate(
            X_train, y_train, X_eval, y_eval, report, ks=args.ablate_ks,
            sample_weight=inputs["train_weight"].get("sample_weight"),
            eval_sample_weight=inputs["eval_weight"].get("sample_weight"),
        )
    return report


def _output_file(output_path: Path) -> Path:
    """The file written: the path with a .json extension guaranteed."""
    if not output_path.name.lower().endswith(".json"):
        return output_path.with_name(output_path.name + ".json")
    return output_path


def _checked_output(output_path: Path, inputs: Sequence[Path]) -> Path:
    """Bind the extension and symlink resolution to the destination being checked."""
    if output_path.name in {"", ".", ".."}:
        raise ValueError("--output needs a file name")
    target = _output_file(output_path).resolve()
    if target.is_dir():
        raise ValueError(f"--output {str(target)!r} is a directory")
    for source in inputs:
        if target == source.resolve() or (
            target.exists() and source.exists() and target.samefile(source)
        ):
            raise ValueError(f"--output would overwrite input file '{source}'")
    if not target.parent.is_dir():
        raise ValueError(f"output folder {str(target.parent)!r} does not exist")
    return target


_UNSUPPORTED = (errno.ENOTSUP, errno.EOPNOTSUPP)  # the volume has no ACLs or xattrs to keep


def _clear_staging_acl(folder: Path) -> None:
    """Remove inherited macOS ACLs before placing report content in the directory."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.acl_init.restype = ctypes.c_void_p
    empty_acl = libc.acl_init(0)
    if not empty_acl:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(folder))
    acl = ctypes.c_void_p(empty_acl)
    try:
        acl_type_extended = 0x100
        if libc.acl_set_file(os.fsencode(folder), acl_type_extended, acl):
            error = ctypes.get_errno()
            if error not in _UNSUPPORTED:
                raise OSError(error, os.strerror(error), str(folder))
    finally:
        libc.acl_free(acl)


def _preserve_report_access(target: Path, tmp: Path, original: os.stat_result) -> None:
    """Give the staged POSIX file the destination's owner, group, ACL and mode."""
    current = tmp.stat()
    if sys.platform != "win32" and (current.st_uid, current.st_gid) != (original.st_uid, original.st_gid):
        os.chown(tmp, original.st_uid, original.st_gid)
    if sys.platform == "darwin":
        import ctypes

        # COPYFILE_ACL copies access rules via file descriptors. A write-only
        # report can supply a descriptor without granting read access.
        libc = ctypes.CDLL(None, use_errno=True)
        try:
            source_fd = os.open(target, os.O_RDONLY)
        except PermissionError:
            source_fd = os.open(target, os.O_WRONLY)
        try:
            destination_fd = os.open(tmp, os.O_WRONLY)
            try:
                if libc.fcopyfile(source_fd, destination_fd, None, 1):
                    error = ctypes.get_errno()
                    if error not in _UNSUPPORTED:
                        raise OSError(error, os.strerror(error), str(target))
            finally:
                os.close(destination_fd)
        finally:
            os.close(source_fd)
    else:
        import shutil

        shutil.copystat(target, tmp)  # includes extended attributes on Linux
        if sys.platform.startswith("linux"):
            # copystat skips unavailable attributes and leaves inherited ACLs.
            acl = "system.posix_acl_access"
            try:
                if acl in os.listxattr(target):
                    os.setxattr(tmp, acl, os.getxattr(target, acl))
                elif acl in os.listxattr(tmp):
                    os.removexattr(tmp, acl)
            except OSError as error:
                if error.errno not in _UNSUPPORTED:
                    raise

    # Changing ownership or writing can clear set-ID bits. Apply the final
    # mode after the content, ownership, and ACL have all been set.
    tmp.chmod(stat.S_IMODE(original.st_mode))
    current = tmp.stat()
    if (current.st_uid, current.st_gid, stat.S_IMODE(current.st_mode)) != (
        original.st_uid, original.st_gid, stat.S_IMODE(original.st_mode)
    ):
        raise PermissionError(f"could not preserve report permissions for {target}")


def _write_report(
    results: Dict[str, Any], output_path: Optional[Path], *,
    checked: Optional[Path] = None, inputs: Sequence[Path] = (),
) -> None:
    output = json.dumps(results, indent=2)
    if output_path is None:
        print(output)
        return
    target = _checked_output(output_path, inputs)
    if checked is not None and target != checked:
        raise ValueError("--output changed during ranking")
    try:
        original = target.stat()
    except FileNotFoundError:
        original = None

    def write_in_place() -> None:
        # Check the opened file before truncating, including when another hard link appeared.
        fd = os.open(target, os.O_WRONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            current = os.fstat(fd)
            if original is None or not os.path.samestat(current, original):
                raise OSError("--output changed during writing")
            if any(os.path.samestat(current, source.stat()) for source in inputs):
                raise OSError("--output would overwrite an input file")
            handle.truncate(0)
            handle.write(output)

    if sys.platform != "win32" and original is not None and os.name == "posix":
        # Rename checks the directory permissions. Preserve the existing
        # behavior of also requiring write access to the original file.
        os.close(os.open(target, os.O_WRONLY | os.O_NONBLOCK))
    if original is not None and os.name == "posix" and original.st_nlink > 1:
        write_in_place()  # a replacement would orphan the other links
        return
    try:
        staging = tempfile.TemporaryDirectory(dir=target.parent)
    except PermissionError:  # e.g. a read-only folder around a writable file
        write_in_place()
        return
    with staging as folder:
        if sys.platform == "darwin":
            _clear_staging_acl(Path(folder))
        tmp = Path(folder) / "report"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666 if original is None else 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(output)
        if original is not None and os.name == "posix":
            try:
                _preserve_report_access(target, tmp, original)
            except PermissionError as denied:
                if denied.errno != errno.EPERM:
                    raise
                # The owner or group cannot be copied; keep them by writing in place.
                write_in_place()
                return
        if sys.platform == "win32" and original is not None:
            import ctypes

            # ReplaceFileW retains the destination DACL and other security metadata.
            if not ctypes.windll.kernel32.ReplaceFileW(str(target), str(tmp), None, 0, None, None):
                failure = ctypes.WinError()
                if failure.winerror in (5, 32):  # access denied or sharing violation
                    raise PermissionError(f"could not replace the report {target}: it may be open in another program or read-only; close it or check its permissions and retry.") from failure
                raise failure
        else:
            os.replace(tmp, target)


def main() -> int:
    """CLI entry point — parse arguments, run the ranking, and output results."""
    parser = _build_parser()
    if len(sys.argv) == 1:
        parser.print_help()
        return 0
    args = parser.parse_args()
    if args.preview and args.output is not None:
        parser.error("--preview cannot be combined with --output")
    if args.timings is not None:
        if not args.preview or not all(math.isfinite(t) and t > 0 for t in args.timings):
            parser.error("--timings requires --preview and two finite positive seconds values")
    # Fail before a long ranking run, not after it.
    checked = None
    inputs = [args.train_data, args.eval_data]
    if args.output is not None:
        if args.feature_groups not in (None, "auto"):
            inputs.append(Path(args.feature_groups))
        try:
            checked = _checked_output(args.output, inputs)
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(f"could not check --output: {error}")
    try:  # every option that needs no file, before any file is read (--categorical auto reads one)
        _seed(args.random_state, "random_state")
        if not _is_positive_int(args.n_repeats):
            raise ValueError(N_REPEATS_MESSAGE)
        for option in (args.max_samples, args.max_train_samples):
            if option is not None:
                _resolve_max_samples(option, 1)
        _validate_max_categories(args.max_categories)
        _validate_n_jobs(args.n_jobs)
        _resolve_scorers(_scoring_names(args))
        if args.feature_groups == "auto":
            _check_threshold(args.auto_groups_threshold)
        if args.ablate_ks is not None and not args.ablate:
            raise ValueError("[!] --ablate-ks needs --ablate.")
        if args.sample_weight == args.target:
            raise ValueError(f"[!] --sample-weight '{args.sample_weight}' is the target column.")
        _check_name_clashes(args)
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    try:
        results = _run_ranking(args)
    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        yaml.YAMLError,
    ) as error:
        parser.error(str(error))
    if results is None:
        return 0
    try:
        _write_report(results, args.output, checked=checked, inputs=inputs)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(f"could not write the report: {error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
