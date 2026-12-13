"""Cost preview and the performance guide's worksheet against actual calls."""

import sys
from functools import wraps

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor

from featranker import FeatureRanker, cli
from featranker.importance import _sample_whole_groups


class Recorder(RegressorMixin, BaseEstimator):
    fits = []
    scores = []

    def fit(self, X, y):
        self.fits.append(X.shape)
        return self

    def predict(self, X):
        self.scores.append(X.shape)
        return X[:, 0]


@pytest.fixture
def job(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for name, size in (("train", 20), ("eval", 12)):
        (tmp_path / f"{name}.csv").write_text(
            "a,b,private_feature,target\n" + "".join(
                f"{i},{i+1},987654321,{i}\n" for i in range(size)
            )
        )
    (tmp_path / "groups.yaml").write_text("private_group: [a, b]\n")
    Recorder.fits.clear()
    Recorder.scores.clear()
    monkeypatch.setattr(FeatureRanker, "init_models",
                        lambda self: {self.task: {"linear": {"recording": Recorder()}}})

    def invoke(*options, seeded=True):
        monkeypatch.setattr(sys, "argv", [
            "featranker", "--task", "reg", "--group", "linear", "--train-data", "train.csv",
            "--eval-data", "eval.csv", "--target", "target", "--scoring", "r2",
            "--feature-groups", "groups.yaml", "--n-repeats", "3", "--quiet",
            "--max-train-samples", ".5", "--max-samples", "4",
            *(["--random-state", "7"] if seeded else []), *options,
        ])
        assert cli.main() == 0
        return capsys.readouterr().out
    return invoke


def test_preview_matches_recorded_work_and_writes_nothing(job, tmp_path, monkeypatch):
    def files():
        return {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    before = files()
    dummy_fits, dummy_scores = [], []
    fit, predict = DummyRegressor.fit, DummyRegressor.predict

    @wraps(fit)
    def fitted(self, X, *args, **kwargs):
        dummy_fits.append(len(X))
        return fit(self, X, *args, **kwargs)

    @wraps(predict)
    def predicted(self, X, *args, **kwargs):
        dummy_scores.append(len(X))
        return predict(self, X, *args, **kwargs)

    monkeypatch.setattr(DummyRegressor, "fit", fitted)
    monkeypatch.setattr(DummyRegressor, "predict", predicted)
    out = job("--preview", "--timings", "2", ".25")
    assert files() == before
    assert not (Recorder.fits or Recorder.scores or dummy_fits or dummy_scores)
    assert all(line.startswith("[*] ") for line in out.splitlines())
    assert "recording" in out and "private" not in out and "987654321" not in out
    assert "2 groups" in out and "3 repeats" in out
    assert "10/20 training" in out and "4/12 evaluation" in out
    assert "240 bytes" in out and "96 bytes" in out
    assert "2 fits" in out and "8 scoring passes" in out and "6 s " in out
    job()
    assert Recorder.fits == [(10, 3)] and dummy_fits == [10]
    assert Recorder.scores == [(4, 3)] * 7 and dummy_scores == [4]


def test_preview_prices_metrics_evidence_and_conditional_refits(job):
    out = job("--preview", "--scoring", "r2,neg_mean_absolute_error", "--evidence",
              "--ablate", "--ablate-ks", "1,2,1", "--timings", "2", ".25")
    assert "17 scoring passes" in out  # 8 per metric plus one primary train score
    assert "up to 4 extra fits" in out and "4 extra scoring passes" in out
    assert "12 evaluation rows" in out
    assert "17.25 s" in out  # 6 fits and 21 passes with every voter


def test_preview_auto_groups_and_uncalibrated_time(job):
    out = job("--preview", "--feature-groups", "auto", "--max-samples", "100")
    assert "2 groups" in out and "12/12 evaluation" in out
    assert "--timings" in out and "peak" in out and "SHAP" in out


def test_unseeded_preview_warns_without_drawing(job, monkeypatch):
    monkeypatch.setattr(cli, "_sample_rows", lambda *a, **kw: pytest.fail("unexpected draw"))
    assert "Unseeded sample" in job("--preview", seeded=False)


def test_preview_checks_seeded_class_coverage_and_zero_weight_draw(job, tmp_path, capsys):
    for name, n in (("train", 20), ("eval", 12)):
        (tmp_path / f"{name}.csv").write_text(
            "a,b,w,target\n" + "".join(f"{i},{i+1},{int(i == 0)},{i % 2}\n" for i in range(n))
        )
    with pytest.raises(SystemExit):
        job("--preview", "--sample-weight", "w", "--max-train-samples", "20",
            "--max-samples", "1")
    assert "zero sample_weight" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        job("--preview", "--task", "clf", "--scoring", "accuracy", "--max-train-samples", "1")
    assert "classes" in capsys.readouterr().err


@pytest.mark.parametrize("options", [
    ["--preview", "--output", "result.json"], ["--preview", "--n-repeats", "0"],
    ["--preview", "--timings", "inf", "1"], ["--preview", "--timings", "1", "-1"],
    ["--preview", "--timings", "1e308", "1"],
    ["--timings", "2", "1"], ["--preview", "--sample-weight", "missing"],
    ["--preview", "--ablate", "--ablate-ks", "3"],
])
def test_preview_rejects_invalid_requests(job, tmp_path, options):
    with pytest.raises(SystemExit) as error:
        job(*options)
    assert error.value.code == 2
    assert not Recorder.fits and not (tmp_path / "result.json").exists()


def test_preview_validates_groups_and_weights(job, tmp_path, capsys):
    (tmp_path / "groups.yaml").write_text("bad: [absent]\n")
    with pytest.raises(SystemExit):
        job("--preview")
    assert "absent" in capsys.readouterr().err
    for name in ("train", "eval"):
        path = tmp_path / f"{name}.csv"
        path.write_text(path.read_text().replace("987654321", "-1"))
    with pytest.raises(SystemExit):
        job("--preview", "--sample-weight", "private_feature", "--feature-groups", "auto")
    assert "weight" in capsys.readouterr().err


def test_shadow_worksheet_and_whole_group_sampling(job):
    x = np.arange(96, dtype=float).reshape(32, 3)
    for _ in range(2):
        ranker = FeatureRanker("reg", group="linear", shadows=True, shadow_seed=0, verbose=False)
        ranker.fit(x[:20], x[:20, 0], ["a", "b", "c"], max_samples=10, random_state=7)
        ranker.rank_features(x[20:], x[20:, 0], scoring="r2", feature_groups={"pair": ["a", "b"]},
                             n_repeats=3, max_samples=4, random_state=7)
    assert Recorder.fits == [(10, 6)] * 2
    assert Recorder.scores == [(4, 6)] * 26  # plus a dummy per split
    assert x[20:].nbytes * 2 == 576 and 4 * 6 * x.itemsize == 192
    assert len(_sample_whole_groups(np.random.default_rng(7), np.repeat(np.arange(4), 3), 4)) == 6
