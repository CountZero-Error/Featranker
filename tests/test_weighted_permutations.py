"""Independent checks of core statistics. Expected to pass unchanged on 2.0.2."""
import json

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

from featranker import ConsensusSelector, FeatureRanker

X = np.random.default_rng(123).normal(size=(120, 3))
Y = 3 * X[:, 0] + X[:, 1]
WEIGHTS = np.linspace(.1, 1, len(X))
GROUPS = np.repeat(np.arange(30), 4)


@pytest.mark.parametrize("mode", ["rows", "within_groups", "circular"])
def test_scores_votes_and_parallel_equivalence(mode):
    def run(jobs):
        r = FeatureRanker(
            "reg", models={"one": Ridge(.2), "two": Ridge(10),
                           "three": RandomForestRegressor(n_estimators=10, random_state=3)},
            families={"one": "linear", "two": "linear"}, shuffle=mode, n_jobs=jobs, verbose=False,
        )
        grouped = mode == "within_groups"
        r.fit(X[:80], Y[:80], feature_names=["a", "b", "c"], sample_weight=WEIGHTS[:80],
              shuffle_groups=GROUPS[:80] if grouped else None)
        return r.rank_features(
            X[80:], Y[80:], scoring=["r2", "neg_mean_absolute_error"],
            feature_groups={"pair": ["a", "b"]}, random_state=7, n_repeats=7,
            sample_weight=WEIGHTS[80:], shuffle_groups=GROUPS[80:] if grouped else None,
        )

    rep = run(1)
    assert json.loads(json.dumps(rep, allow_nan=False)) == run(2)
    first = rep["consensus"][0]
    assert first["feature_group"] == "pair"
    assert first["n_models"] == 3 and first["n_families"] == 2
    model = Ridge(.2).fit(X[:80], Y[:80], sample_weight=WEIGHTS[:80])

    def score(arr):
        return r2_score(Y[80:], model.predict(arr), sample_weight=WEIGHTS[80:])

    dummy = np.average(Y[:80], weights=WEIGHTS[:80])
    expected = r2_score(Y[80:], np.full(40, dummy), sample_weight=WEIGHTS[80:])
    assert np.isclose(rep["baseline_score"], expected)
    assert np.isclose(rep["models"]["one"]["evaluation_score"], score(X[80:]))
    generator = np.random.default_rng(7)
    for key, cols in [("pair", [0, 1]), ("c", [2])]:
        manual = []
        for _ in range(7):
            xp = X[80:].copy()
            if mode == "rows":
                ix = generator.permutation(40)
            elif mode == "within_groups":
                ix = (np.argsort(generator.random(40).reshape(-1, 4), axis=1).ravel()
                      + np.repeat(np.arange(0, 40, 4), 4))
                assert (GROUPS[80:][ix] == GROUPS[80:]).all()
            else:
                ix = np.roll(np.arange(40), generator.integers(1, 40))
            xp[:, cols] = xp[ix][:, cols]
            manual.append(score(X[80:]) - score(xp))
        assert np.allclose(manual, rep["models"]["one"]["importance"][key]["values"])


def test_selector_preserves_group_and_order():
    sel = ConsensusSelector("reg", "r2", cv=GroupKFold(5), shuffle="within_groups",
                            models={"m": Ridge()}, k=1, feature_groups={"pair": ["x0", "x1"]},
                            n_repeats=3, random_state=1)
    sel.fit(X, Y, groups=GROUPS, sample_weight=WEIGHTS)
    assert sel.get_support().tolist() == [True, True, False]
    assert np.array_equal(sel.transform(X), X[:, :2])
    assert len(sel.report_["splits"]) == 5 and not sel.report_["failures"]
