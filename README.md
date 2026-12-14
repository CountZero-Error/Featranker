<div align="center">

<a id="featranker"></a>

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/featranker-banner.svg" alt="FEATRANKER // FEATURE RANKING // FIELD MANUAL // REV 2.3.0. FEATRANKER: Feature ranking you can check. Held-out data, dummy baseline, one consensus." width="100%">

<p>Rank the feature groups your models rely on, checked on held-out data against a dummy baseline.</p>
<p>
  <a href="https://pypi.org/project/featranker/"><img src="https://img.shields.io/pypi/v/featranker?style=for-the-badge&logo=pypi&logoColor=FFB000&label=pypi&labelColor=1C1B19&color=FFB000" alt="PyPI"></a><a href="https://pypi.org/project/featranker/"><img src="https://img.shields.io/badge/python-%E2%89%A53.10-FFB000?style=for-the-badge&logo=python&logoColor=FFB000&labelColor=1C1B19" alt="Python"></a><a href="https://github.com/CountZero-Error/Featranker/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/CountZero-Error/Featranker/tests.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=FFB000&label=tests&labelColor=1C1B19&color=FFB000" alt="Tests"></a><a href="https://github.com/CountZero-Error/Featranker/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-FFB000?style=for-the-badge&labelColor=1C1B19" alt="MIT License"></a>
</p>
<p>
  <a href="https://github.com/CountZero-Error/Featranker#-01--install"><b>01 Install</b></a> &nbsp;│&nbsp;
  <a href="https://github.com/CountZero-Error/Featranker#-02--quick-start"><b>02 Quick start</b></a> &nbsp;│&nbsp;
  <a href="https://github.com/CountZero-Error/Featranker#-03--10-minute-recipe"><b>03 Recipe</b></a> &nbsp;│&nbsp;
  <a href="https://github.com/CountZero-Error/Featranker#-04--how-it-works"><b>04 How it works</b></a> &nbsp;│&nbsp;
  <a href="https://github.com/CountZero-Error/Featranker#-07--docs"><b>07 Docs</b></a> &nbsp;│&nbsp;
  <a href="https://github.com/CountZero-Error/Featranker/releases"><b>Releases</b></a>
</p>

English · [简体中文](https://github.com/CountZero-Error/Featranker/blob/main/README.zh-CN.md)

</div>

**Maintenance only.** 2.3.0 is the final planned feature release. Future patches are reserved for critical correctness defects, security vulnerabilities and breaking dependency changes. There is no scheduled release cycle.

FeatRanker trains many models, measures permutation importance on **separate** evaluation data, and combines each model's ranking into one consensus. It ships with **40 built-in models** (22 classification, 18 regression), or you can bring your own scikit-learn estimators and pipelines. Optional shuffled shadow features show which groups beat pure noise.

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/why-featranker.svg" alt="" width="100%">

## ⟡ Why FeatRanker

<table>
  <tr>
    <td width="33%" valign="top"><h4>▸ Held-out by design</h4> <code>fit()</code> takes training data and <code>rank_features()</code> a separate evaluation set.</td>
    <td width="33%" valign="top"><h4>▸ Semantic feature groups</h4> One-hot or related columns are permuted together.</td>
    <td width="33%" valign="top"><h4>▸ Rank consensus</h4> Aggregates <i>ranks</i>, with one vote per model family.</td>
  </tr>
  <tr>
    <td width="33%" valign="top"><h4>▸ Dummy-baseline gate</h4> Only models that strictly beat a dummy vote.</td>
    <td width="33%" valign="top"><h4>▸ Parallel &amp; reproducible</h4> <code>n_jobs</code> runs models in parallel; seeded runs match the sequential result.</td>
    <td width="33%" valign="top"><h4>▸ Auditable reports</h4> Scores, repeat importances, provenance and failures, as strict JSON.</td>
  </tr>
</table>

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/01-install.svg" alt="" width="100%">

## ◆ 01 · Install

```bash
pip install featranker
```

Requires **Python ≥ 3.10** and scikit-learn ≥ 1.5. Extras:

| Extra | Adds | Install |
|---|---|---|
| `xgboost` | XGBoost models | `pip install "featranker[xgboost]"` |
| `catboost` | CatBoost models | `pip install "featranker[catboost]"` |
| `all` | XGBoost and CatBoost only | `pip install "featranker[all]"` |
| `plot` | matplotlib, for `report.plot()` | `pip install "featranker[plot]"` |
| `shap` | SHAP summaries for `evidence=True` (shap ≥ 0.49); not part of `[all]` | `pip install "featranker[shap]"` |

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/02-quick-start.svg" alt="" width="100%">

## ◆ 02 · Quick start

The caller owns splitting and preprocessing: fit on training data, then rank on a separate evaluation set. This example runs as is.

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from featranker import FeatureRanker

data = load_diabetes()
X_train, X_eval, y_train, y_eval = train_test_split(
    data.data, data.target, test_size=0.3, random_state=0
)

ranker = FeatureRanker(task="reg", group="tree")
ranker.fit(X_train, y_train, feature_names=list(data.feature_names))

report = ranker.rank_features(
    X_eval,
    y_eval,
    scoring="neg_mean_absolute_error",
    feature_groups={"serum": ["s1", "s2", "s3", "s4", "s5", "s6"]},
    random_state=42,
)

for row in report["consensus"]:
    print(f"{row['feature_group']:>6}  median rank {row['median_rank']:.1f}  ({row['n_models']} models)")
```

```text
 serum  median rank 1.0  (7 models)
   bmi  median rank 2.0  (7 models)
    bp  median rank 3.0  (7 models)
   sex  median rank 4.0  (7 models)
   age  median rank 5.0  (7 models)
```

![Consensus plot for the quick-start example](https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/consensus.png)

Output shown with the `xgboost` and `catboost` extras installed; a core-only install has fewer tree models, so `n_models` is lower. The decision tree scored worse than the dummy baseline, so it stays in the report without a vote; see [Reading the report](https://github.com/CountZero-Error/Featranker/blob/main/docs/report.md#reading-the-report).

For a faster run, `group="fast"` fits one model per family, about a third of the models ([details](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/performance.md)). A classification walk-through on real data is in [Getting started](https://github.com/CountZero-Error/Featranker/blob/main/docs/getting-started.md#a-classification-example). From the command line:

```bash
featranker --task reg --train-data train.csv --eval-data eval.csv \
  --target target --scoring neg_mean_absolute_error --output report.json
```

> **Tip.** NumPy training matrices require `feature_names`; pandas DataFrames keep their column names. The [manual](https://github.com/CountZero-Error/Featranker/blob/main/docs/README.md) covers every parameter, your own models, `n_jobs`, the CLI and the input contract.

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/03-10-minute-recipe.svg" alt="" width="100%">

## ◆ 03 · 10-minute recipe

From a ranking to a validated subset on three disjoint sets of rows: train (fit), validation (rank and choose `k`), and test (touched once, at the end). The script ranks on the validation rows, checks support, chooses `k` from the validation ablation curve, then validates the chosen groups against all features on the test rows with `ablate()`. It runs as is and uses only scikit-learn models (`group="fast"`).

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from featranker import FeatureRanker

data = load_diabetes()
names = list(data.feature_names)
X_dev, X_test, y_dev, y_test = train_test_split(data.data, data.target, test_size=0.3, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.4, random_state=0)

ranker = FeatureRanker(task="reg", group="fast", verbose=False)
ranker.fit(X_train, y_train, feature_names=names)
report = ranker.rank_features(X_val, y_val, scoring="r2", random_state=42)

print("voting models:", report["consensus"][0]["n_models"])
print("findings:", [f["code"] for f in report.summary()])

validation = ranker.ablate(X_train, y_train, X_val, y_val, report, ks=[1, 2, 3, 5, 10])
curve = validation["ablation"]["curve"]
best = max(curve, key=lambda row: row["median_score"])
k = best["k"]
print("chosen groups:", best["feature_groups"], f"(k={k}, validation r2 {best['median_score']:.2f})")

test = ranker.ablate(X_train, y_train, X_test, y_test, report, ks=[k, 10])
scores = {row["k"]: row["median_score"] for row in test["ablation"]["curve"]}
chosen, everything = scores[k], scores[10]
print(f"test r2, chosen {k} groups: {chosen:.2f}   all 10 groups: {everything:.2f}")
```

```text
voting models: 5
findings: ['tied_groups', 'tied_groups', 'within_noise']
chosen groups: ['bmi', 's5', 'bp', 's4', 's3'] (k=5, validation r2 0.46)
test r2, chosen 5 groups: 0.13   all 10 groups: 0.15
```

What this shows:

- Five models voted, but `summarize()` says several groups are tied and three are within noise, so the order below the top is not firm.
- The validation curve, which includes `k=10` (all features), picked `k=5`, and that choice is frozen before the test rows are touched.
- On the untouched test rows the five groups score r2 0.13 against 0.15 for all ten: selection did **not** beat using every feature here, and a smaller feature set is the only gain. The drop from validation to test is mostly two small splits, and partly optimism from choosing `k` on validation (see [Ablation curve](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/selection.md#ablation-curve)).
- Report the test number, and do not change the choice because of it, or the test rows become part of the selection.
- To decide again, use new development data (or cross-validate inside the training rows) and test once more on unused rows.

For a resampled report with `family_disagreement`, [compare the subset with and without the flagged groups](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/selection.md#check-flagged-groups-on-unseen-rows). The example tests both models against all features and leaves the choice to you.

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/04-how-it-works.svg" alt="" width="100%">

## ◆ 04 · How it works

```text
   fit()                 train every model + a dummy baseline (training data)
 ▸ rank_features()       score every model on the evaluation data
 ▸ shuffle groups        permute each feature group n_repeats times
 ▸ rank per model        importance = score drop; rank the groups
 ▸ dummy gate            only models that beat the dummy vote
 ▸ one vote per family   near-duplicate models cannot outvote the rest
 ▸ consensus             median / mean rank per feature group
```

```text
importance = model_score - model_score_after_shuffling
```

Every model uses the same scorer; `evaluation_score` is each model's unshuffled score and `baseline_score` is the dummy's, used only for the vote. Built-in linear models are wrapped in a `StandardScaler` pipeline fit on training data only; tree models and your own models are used as given.

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/05-when-to-use-featranker.svg" alt="" width="100%">

## ◆ 05 · When to use FeatRanker

**Good fit**

- You want to know which feature groups several different models rely on.
- You want a ranking you can check: family consensus, dummy baseline, shadow features, `ablate()` curve.
- You need leakage control, semantic feature groups, and visible model failures.

**Not a fit, or read with care**

- **n is tiny.** A few dozen evaluation rows give mostly noise; stop at ties and `within_noise` findings, or use `rank_resampled()` to see how much the order moves.
- **You need causal claims.** Permutation importance shows how fitted models use a feature, not what happens if you change it.
- **You want one model's importance.** The consensus spans many models; for one model use scikit-learn's `permutation_importance`.
- **p is very wide and you have no feature groups.** Cost grows with the number of groups; group columns, use `group="fast"`, or see the [performance guide](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/performance.md).
- **You would shrink a real-data feature set with `min_shadow_share=0.5` alone.** In the [real-data study](https://github.com/CountZero-Error/Featranker/blob/main/docs/realdata.md) it kept as little as 1% of the features on some datasets and lost held-out score; choose `k` from the ablation curve with nested cross-validation.
- **You would trust the shadow p- or q-values as calibrated.** They are experimental; see the [report guide](https://github.com/CountZero-Error/Featranker/blob/main/docs/report.md) and the [benchmark](https://github.com/CountZero-Error/Featranker/blob/main/docs/benchmark.md), which also shows where FeatRanker loses.

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/06-feature-map.svg" alt="" width="100%">

## ◆ 06 · Feature map

| I want to... | Use | Guide |
|---|---|---|
| See why a ranking looks the way it does | `evidence=True` | [Evidence](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/noise-and-evidence.md#evidence) |
| Group correlated features | `auto_groups(X)`, `ConsensusSelector(feature_groups="auto")`, `--feature-groups auto` | [auto_groups](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/selection.md#grouping-correlated-features-with-auto_groups) |
| Measure how stable the ranking is | `rank_resampled()` | [Resampled ranking](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/validation.md#resampled-ranking) |
| See which families beat shuffled shadows | `shadows=True`, `min_shadow_families` | [Family evidence](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/noise-and-evidence.md#family-evidence) |
| Test whether the top groups are enough | `ranker.ablate(...)`, `--ablate` | [Ablation curve](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/selection.md#ablation-curve) |
| Compare repeated runs | `run` block, `summarize()` | [Comparing runs](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/selection.md#comparing-runs) |
| Select features inside a Pipeline | `ConsensusSelector` | [ConsensusSelector](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/selection.md#consensusselector-in-a-pipeline) |
| Rank data with missing values | `missing="impute"` | [Missing values](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/data.md#missing-values) |
| Rank text or category columns | `categorical="auto"` | [Categorical features](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/data.md#categorical-features) |
| Weight rows | `sample_weight=`, `--sample-weight` | [Sample weights](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/data.md#sample-weights) |
| Give custom models named columns | `model_input="dataframe"` | [Columns by name](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/custom-models.md#columns-by-name) |
| Score with several metrics | `scoring=["r2", ...]` | [Several metrics](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/models-and-scoring.md#several-metrics) |
| Respect grouped or time-ordered rows | `shuffle="within_groups"` with `shuffle_groups=`, `"circular"` | [Dependent rows](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/validation.md#shuffling-dependent-rows) |
| Speed up evaluation on big data | `max_samples=` | [Fewer evaluation rows](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/performance.md#fewer-evaluation-rows-max_samples) |
| Fit on large training data | `fit(max_samples=)`, `max_categories=` | [Large data](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/performance.md#large-data) |

> **Important.** Ranking belongs inside the training portion of validation. In nested validation, fit and rank on inner folds only and keep the outer test fold untouched until final evaluation; never use outer-fold or final-test rankings to choose features. [`ConsensusSelector`](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/selection.md#consensusselector-in-a-pipeline) does this for you as a `Pipeline` step.

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/07-docs.svg" alt="" width="100%">

## ◆ 07 · Docs

| Page | Contents |
|---|---|
| [**Getting started**](https://github.com/CountZero-Error/Featranker/blob/main/docs/getting-started.md) and [**Concepts**](https://github.com/CountZero-Error/Featranker/blob/main/docs/concepts.md) | A first ranking (regression and real-data classification), and how the ranking is decided |
| [**Guides**](https://github.com/CountZero-Error/Featranker/blob/main/docs/README.md) | Models and scoring, custom models, data, validation, noise and evidence, selection, performance |
| [**Command line**](https://github.com/CountZero-Error/Featranker/blob/main/docs/cli.md), [**Reference**](https://github.com/CountZero-Error/Featranker/blob/main/docs/reference.md) and [**Troubleshooting**](https://github.com/CountZero-Error/Featranker/blob/main/docs/troubleshooting.md) | Every flag, every public name, and common errors with a short FAQ |
| [**Report**](https://github.com/CountZero-Error/Featranker/blob/main/docs/report.md) | Reading results, resampled reports, report structure, ranking and failure rules |
| [**Models**](https://github.com/CountZero-Error/Featranker/blob/main/docs/models.md) and [**API**](https://github.com/CountZero-Error/Featranker/blob/main/docs/api.md) | The 40 built-in models and known issues; public API, stability policy, releases |
| [**Benchmark**](https://github.com/CountZero-Error/Featranker/blob/main/docs/benchmark.md) and [**Real-data study**](https://github.com/CountZero-Error/Featranker/blob/main/docs/realdata.md) | The selector against Boruta and others on synthetic data (including where it loses), and held-out results on real datasets |

The whole manual is also available in 简体中文: [docs/zh-CN/README.md](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/README.md).

<details>
<summary>Scope</summary>

`FeatureRanker` does not tune models. It encodes only the columns you mark as `categorical`, rejects missing values unless `missing="impute"` (a per-split median inside the built-in models), and changes the target only by encoding classification labels to `0..n_classes-1` internally (see [Usage](https://github.com/CountZero-Error/Featranker/blob/main/docs/guide/data.md#labels-and-data-handling)). SHAP summaries (`evidence=True`) are not used in the ranking. `ConsensusSelector` selects features inside validation, and `rank_resampled()` splits data only to measure stability. Results depend on the evaluation sample, scorer, estimators, correlated predictors and permutation design.

</details>

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/development.svg" alt="" width="100%">

## ⟡ Development

```bash
git clone https://github.com/CountZero-Error/Featranker.git
cd Featranker
pip install -e '.[test]'
python -m pytest -q
```

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/license.svg" alt="" width="100%">

## ⟡ License

Released under the [MIT License](https://github.com/CountZero-Error/Featranker/blob/main/LICENSE).

---

<div align="center">
<p><sub><code>■ END OF TAPE ■</code> &nbsp;│&nbsp; Built by <a href="https://github.com/CountZero-Error">CountZero</a> &nbsp;│&nbsp; <a href="https://github.com/CountZero-Error/Featranker#featranker">Rewind ↑</a></sub></p>
</div>
