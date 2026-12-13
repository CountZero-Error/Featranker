"""Reproduce the audit's single-process allocation and copy measurements."""
import gc
import tracemalloc

import numpy as np
from sklearn.linear_model import LinearRegression

from featranker import FeatureRanker, evidence


def main():
    rng = np.random.default_rng(123)
    feats = rng.normal(size=(20100, 40))
    labels = feats[:, 0]
    names = [f"f{j}" for j in range(40)]
    for count in (1, 12):
        ranker = FeatureRanker(
            "reg", models={f"r{i}": LinearRegression() for i in range(count)}, verbose=False,
        )
        ranker.fit(feats[:100], labels[:100], feature_names=names)
        for limit in (None, .6, 1.0):
            gc.collect()
            tracemalloc.start()
            rep = ranker.rank_features(
                feats[100:], labels[100:], scoring="r2", n_repeats=1, max_samples=limit,
                random_state=1, feature_groups={"all": names},
            )
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            assert len(rep["models"]) == count
            print(f"[*] {count} models, max_samples={limit}, peak traced {peak / 2**20:.2f} MiB")

    class Meter(np.ndarray):
        copied = 0

        def __getitem__(self, idx):
            out = super().__getitem__(idx)
            if isinstance(idx, np.ndarray) and idx.dtype == bool and idx.ndim == 1:
                if out.ndim == 2 and out.shape[1] == self.shape[1]:
                    Meter.copied += out.nbytes
            return out

    for width in (20, 40, 80):
        data = rng.normal(size=(500, width))
        data[0, :] = np.nan
        Meter.copied = 0
        got = evidence._spearman_matrix(data.view(Meter))
        expected = evidence._spearman_matrix(data[1:])
        assert np.allclose(got, expected)
        print(f"[*] {width} columns, cumulative full-width row copies {Meter.copied / 2**20:.2f} MiB")


if __name__ == "__main__":
    main()
