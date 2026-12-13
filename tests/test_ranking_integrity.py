"""Regression cases for ranking, ablation and model inputs from the 2.0.2 audit."""
import json
import pickle

import numpy as np
import pytest
from sklearn import config_context
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier

from featranker import FeatureRanker
from featranker import evidence, importance

X = np.random.default_rng(123).normal(size=(120, 3))
Y = 3 * X[:, 0] + X[:, 1]
NAMES = ["a", "b", "c"]


def fitted(x=X, y=Y, *, task="reg", model=None, **opts):
    estimator = LinearRegression() if model is None else model
    ranker = FeatureRanker(task, models={"m": estimator}, verbose=False, **opts)
    return ranker.fit(x[:80], y[:80], feature_names=NAMES)


def ranked(r, x=X, y=Y, scoring="r2", **kwargs):
    return r.rank_features(x[80:], y[80:], scoring=scoring, n_repeats=2, random_state=5, **kwargs)


def curve(r, p, x=X, y=Y, **kwargs):
    return r.ablate(x[:80], y[:80], x[80:], y[80:], p, **kwargs)["ablation"]


class LocalEstimator(RegressorMixin, BaseEstimator):
    def __init__(self, api_key="audit-only-sentinel", options=None):
        self.api_key = api_key
        self.options = options

    def fit(self, X, y):
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return X[:, 0] * 3


def test_report_does_not_disclose_custom_key():
    p = ranked(fitted(model=LocalEstimator()))
    assert "audit-only-sentinel" not in json.dumps(p)


def test_credential_containers_hide_descendants_and_leave_other_settings_visible():
    class Credentials(BaseEstimator):
        def __init__(self, value, metadata):
            self.value, self.metadata = value, metadata

    class Client(LocalEstimator):
        def __init__(self, credentials, retries=1):
            self.credentials, self.retries = credentials, retries

    def client(key, retries=1):
        return fitted(model=Client(Credentials(key, [key]), retries))

    original = ranked(client("private-marker"))
    rotated = client("new-marker")
    current = ranked(rotated)
    assert "private-marker" not in json.dumps(original)
    entry = original["models"]["m"]
    assert all("credentials" not in key for field in ("params", "param_hashes", "components")
               for key in entry[field])
    assert original.compare(current)["status"] == "comparable"
    entry["params"]["credentials__value"] = "private-marker"
    entry["param_hashes"]["credentials__metadata"] = "old-hash"
    entry["components"]["credentials"] = "Credentials"
    assert original.compare(current)["status"] == "comparable"
    cleaned = rotated.ablate(X[:80], Y[:80], X[80:], Y[80:], original, ks=[3])
    assert "private-marker" not in json.dumps(cleaned) and "old-hash" not in json.dumps(cleaned)
    assert "private-marker" in json.dumps(original)
    with pytest.raises(ValueError, match="parameters"):
        curve(client("new-marker", retries=2), original, ks=[3])


def test_nested_credentials_are_omitted_even_when_comparing_an_old_report():
    from sklearn.pipeline import make_pipeline

    def estimator(key, retries=1):
        return make_pipeline(LocalEstimator(api_key=key, options={"access-token": key, "retries": retries}))

    report = ranked(fitted(model=estimator("original-key")))
    entry = report["models"]["m"]
    assert "original-key" not in json.dumps(report)
    assert "localestimator__api_key" not in entry["params"]
    new = fitted(model=estimator("rotated-key"))
    assert ranked(new)["models"]["m"]["param_hashes"] == entry["param_hashes"]
    entry["params"]["localestimator__api_key"] = "original-key"
    entry["param_hashes"]["localestimator__password"] = "old-hash"
    copied = new.ablate(X[:80], Y[:80], X[80:], Y[80:], report, ks=[3])
    assert "original-key" not in json.dumps(copied) and "old-hash" not in json.dumps(copied)
    assert "original-key" in json.dumps(report)
    with pytest.raises(ValueError, match="parameters"):
        curve(fitted(model=estimator("rotated-key", retries=2)), report, ks=[3])


def test_refuse_other_task():
    labels = np.where(Y >= 0, 20, 10)
    model = DecisionTreeClassifier(random_state=0)
    classifier = fitted(y=labels, task="clf", model=model)
    other = fitted(y=labels, task="reg", model=model)
    report = ranked(classifier, y=labels, scoring="neg_mean_squared_error")
    assert curve(classifier, report, y=labels, ks=[3])["curve"][0]["median_score"] == pytest.approx(-0.1)
    with pytest.raises(ValueError):
        curve(other, report, y=labels, ks=[3])


@pytest.mark.parametrize("bad", ["duplicate", "unknown_outside_k", "overlap"])
def test_check_entire_group_map(bad):
    r = fitted()
    p = json.loads(json.dumps(ranked(r)))
    if bad == "duplicate":
        p["consensus"][1] = p["consensus"][0]
    elif bad == "unknown_outside_k":
        p["feature_groups"]["c"] = ["other_column"]
    else:
        p["feature_groups"]["a"] = ["c"]
    with pytest.raises(ValueError):
        curve(r, p, ks=[1] if bad == "unknown_outside_k" else [1, 2, 3])


def test_ablation_only_scores_real_rows():
    r = fitted()

    def order_sensitive(model, x, y):
        if not np.array_equal(x[:, 0], X[80:, 0]):
            raise ValueError("rows changed")
        return model.score(x, y)

    block = curve(r, ranked(r), ks=[1, 3], scoring=order_sensitive)
    assert block["curve"][-1]["median_score"] == pytest.approx(1.0)
    assert not block["failures"]


@pytest.mark.parametrize("missing", [None, np.nan])
def test_missing_label_is_not_a_class(missing):
    y = np.where(Y >= 0, 1.0, 0.0)
    if missing is None:
        y = np.where(y, "cat", "dog").astype(object)
    y[3] = missing
    with pytest.raises(ValueError):
        fitted(y=y, task="clf", model=DecisionTreeClassifier(random_state=0))


@pytest.mark.parametrize("missing", [np.nan, np.datetime64("NaT", "ns"), np.timedelta64("NaT", "ns")])
def test_missing_markers_in_mixed_label_lists(missing):
    labels = ["cat", "dog"] * 60
    labels[3] = missing
    with pytest.raises(ValueError, match="missing targets"):
        fitted(y=labels, task="clf", model=DecisionTreeClassifier())


def test_invalid_targets_fail_before_resampling_or_subsampling():
    pd = pytest.importorskip("pandas")
    with pytest.raises(ValueError, match="missing targets"):
        fitted(y=pd.Series([pd.NA] + [1] * 119, dtype="Int64"), task="clf")
    y = Y.copy()
    y[-1] = np.inf
    r = FeatureRanker("reg", models={"m": LocalEstimator()}, verbose=False)
    with pytest.raises(ValueError, match="finite"):
        r.fit(X, y, feature_names=NAMES, max_samples=10, random_state=2)
    with pytest.raises(ValueError, match="finite"):
        r.rank_resampled(X, y, scoring="r2", feature_names=NAMES, cv=2)
    with pytest.raises(ValueError, match="finite"):
        ranked(fitted(), y=y, max_samples=10)


def mixed():
    x = X.astype(object)
    x[:, 2] = np.where(X[:, 2] > 0, "north", "south")
    return x


def test_parallel_and_sequential_same_models_with_pandas_output():
    pytest.importorskip("pandas")
    x = mixed()
    with config_context(transform_output="pandas"):
        def run(jobs):
            r = FeatureRanker("reg", group="fast", categorical=["c"], n_jobs=jobs, verbose=False)
            r.fit(x[:80], Y[:80], feature_names=NAMES)
            return ranked(r, x)
        one, two = run(1), run(2)
    assert one["models"].keys() == two["models"].keys()
    assert "ridge_regression" in one["models"] and not one["failures"]


def test_sample_is_shared_across_model_jobs(monkeypatch):
    r = FeatureRanker("reg", models={str(i): Ridge() for i in range(5)}, verbose=False)
    r.fit(X[:80], Y[:80], feature_names=NAMES)
    original = importance._run_models

    def inspect(worker, jobs, *args, **kwargs):
        if worker is importance._rank_model:
            assert all(np.shares_memory(jobs[0][3], j[3]) for j in jobs)
        return original(worker, jobs, *args, **kwargs)

    monkeypatch.setattr(importance, "_run_models", inspect)
    ranked(r, max_samples=0.6)


def test_changed_integer_feature_changes_fingerprint():
    x = (X * 15).astype(np.int64)
    x[:, 2] = 2**53
    r = fitted(x)
    p = ranked(r, x)
    x[83, 2] += 1
    assert ranked(r, x)["run"]["data_sha256"] != p["run"]["data_sha256"]


def test_ablation_explains_failed_baseline():
    def no_dummy(model, x, y):
        if isinstance(model, DummyRegressor):
            raise ValueError("no dummy supported")
        return model.score(x, y)
    r = fitted()
    block = curve(r, ranked(r), ks=[3], scoring=no_dummy)
    assert block["curve"][0]["median_score"] == pytest.approx(1.0)
    assert block["baseline_score"] is None
    assert "no dummy supported" in json.dumps(block["failures"])


def test_avoid_reusing_width_dependent_baseline():
    def by_width(model, x, y):
        return model.score(x, y) - 0.01 * x.shape[1]
    r = fitted()
    p = ranked(r)
    full = curve(r, p, ks=[3], scoring=by_width)
    both = curve(r, p, ks=[1, 3], scoring=by_width)
    last = both["curve"][-1].get("baseline_score", both["baseline_score"])
    assert last == pytest.approx(full["baseline_score"])


def test_unavailable_baseline_stays_null_on_its_own_row():
    def no_narrow_dummy(model, x, y):
        if isinstance(model, DummyRegressor) and x.shape[1] == 1:
            raise ValueError("unsupported width")
        return model.score(x, y)

    r = fitted()
    block = curve(r, ranked(r), ks=[1, 3], scoring=no_narrow_dummy)
    assert block["curve"][0]["baseline_score"] is None
    assert block["curve"][1]["baseline_score"] == block["baseline_score"] is not None
    assert len(block["failures"]) == 1 and block["failures"][0]["k"] == 1


def test_no_full_width_copy_per_incomplete_pair():
    class Track(np.ndarray):
        copies = 0

        def __getitem__(self, index):
            out = super().__getitem__(index)
            if isinstance(index, np.ndarray) and index.dtype == bool and index.ndim == 1:
                if out.ndim == 2 and out.shape[1] == 10:
                    Track.copies += 1
            return out

    x = np.random.default_rng(42).normal(size=(100, 10))
    x[0, :] = np.nan
    result = evidence._spearman_matrix(x.view(Track))
    assert np.allclose(result, evidence._spearman_matrix(x[1:]))
    assert Track.copies <= 1


@pytest.mark.parametrize("task, name", [("reg", "catboost_regressor"), ("clf", "catboost")])
def test_builtin_fit_leaves_no_catboost_logs(tmp_path, monkeypatch, task, name):
    pytest.importorskip("catboost")
    monkeypatch.chdir(tmp_path)
    r = FeatureRanker(task, group="tree", verbose=False)
    y = Y if task == "reg" else (Y > 0).astype(int)
    r.fit(X[:80], y[:80], feature_names=NAMES)
    assert name in r.trained_models
    report = ranked(r, y=y, scoring="r2" if task == "reg" else "accuracy")
    params = report["models"][name]["params"]
    key = next(k for k in params if k.endswith("allow_writing_files"))
    assert params.pop(key) is False
    assert name in curve(r, report, y=y, ks=[3])["models"]
    assert not (tmp_path / "catboost_info").exists()


def test_infinite_numeric_category_rejected():
    x = mixed()
    x[5, 2] = np.inf
    with pytest.raises(ValueError):
        fitted(x, categorical=["c"])


def test_short_matrix_has_validation_error():
    x = mixed()
    r = fitted(x, categorical=["c"])
    with pytest.raises(ValueError, match="column|feature"):
        ranked(r, x[:, :2])


@pytest.mark.parametrize("kind", ["int64", "uint64", "frame", "nullable", "list"])
def test_integer_provenance_survives_validation_and_resampling(kind):
    from featranker import ConsensusSelector
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    bits = 63 if kind == "uint64" else 53
    x = (100 + 15 * X).astype("uint64" if bits == 63 else "int64")
    x[:, 2] = 2**bits
    changed = x.copy()
    changed[:, 2] += 1

    def convert(values):
        if kind in ("frame", "nullable"):
            pd = pytest.importorskip("pandas")
            frame = pd.DataFrame(values, columns=NAMES).astype({"a": float})
            if kind == "nullable":
                frame["c"] = frame["c"].astype("Int64")
                frame.loc[0, "c"] = pd.NA
            return frame
        if kind == "list":
            return [[float(a), b, c] for a, b, c in values.tolist()]
        return values

    x1, x2 = convert(x), convert(changed)
    model = make_pipeline(SimpleImputer(), Ridge())
    r = fitted(x1, model=model, missing="impute")
    report = ranked(r, x1)
    assert report["run"]["fingerprint_scheme"] == 3
    assert ranked(r, x2)["run"]["data_sha256"] != report["run"]["data_sha256"]
    assert curve(r, report, x1, ks=[1])["same_holdout"]
    with pytest.raises(ValueError, match="training data"):
        curve(r, report, x2, ks=[1])
    reports = [
        ConsensusSelector("reg", "r2", k=1, cv=2, n_repeats=1, missing="impute",
                          random_state=0, models={"m": model}).fit(v, Y).report_
        for v in (x1, x2)
    ]
    a, b = reports
    assert a["run"]["data_sha256"] != b["run"]["data_sha256"]
    for first, second in zip(a["splits"], b["splits"]):
        for key in ("data_sha256", "train_data_sha256"):
            assert first["report"]["run"][key] != second["report"]["run"][key]


def test_scheme_two_pickle_and_legacy_large_integer_warning():
    x = (X * 15).astype(np.int64)
    x[:, 2] = 2**53
    r = fitted(x)
    r.fingerprint_scheme_ = 2
    r.train_data_sha256_ = importance._fingerprint(NAMES, x[:80].astype(float), Y[:80], scheme=2)
    loaded = pickle.loads(pickle.dumps(r))
    report = ranked(loaded, x)
    assert report["run"]["fingerprint_scheme"] == 2
    with pytest.warns(UserWarning, match="Legacy fingerprints"):
        block = curve(loaded, report, x, ks=[1])
    assert block["same_holdout"] and block["fingerprint_scheme"] == 3
    with pytest.warns(UserWarning, match="Legacy fingerprints"):
        assert curve(fitted(x), report, x, ks=[1])["same_holdout"]
    x[0, 0] += 1
    with pytest.raises(ValueError, match="training data"):
        curve(loaded, report, x, ks=[1])
