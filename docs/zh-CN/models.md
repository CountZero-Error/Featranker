# 模型

[English](../models.md) · 简体中文

[手册](README.md) | [快速入门](getting-started.md) | [参考](reference.md)

模型条目来自 [`importance_config.yaml`](../../featranker/importance_config.yaml)。**键**列中的名称出现在报告和结构化失败中。用 `group="linear"` 选择**模型组**（线性行：线性模型、判别分析、朴素贝叶斯和核方法模型），或用 `group="tree"`，或 `group="all"`（默认）。`group="fast"` 只运行**快速**列中标记的模型：每个候选模型族一个代表，分类 7 个，回归 5 个。通常与 `"all"` 投票的模型族相同，但代表模型可能失败或得分低于哑基线（dummy baseline），这时它所在的模型族不投票，而在 `"all"` 中该族的其他成员可能投票（见[速度](guide/performance.md)）。**模型族**列把相近的变体归为一组；每个模型族在共识中投一票（见[报告](report.md#reading-the-report)）。

内置线性模型在内部做了标准化（只在训练数据上拟合的 `StandardScaler`，位于管道内）；树模型不做。使用 `missing="impute"` 时，每个内置模型还会先经过一个中位数 `SimpleImputer`，即使是原生处理 NaN 的模型也不例外；见[缺失值](guide/data.md#缺失值)。

## 分类：22 个模型

| 模型组 | 模型族 | 键 | 估计器 | 快速 |
|---|---|---|---|:---:|
| 线性 | `logistic` | `logistic_regression` | `LogisticRegression` | ✔ |
| 线性 | `logistic` | `logistic_regression_l1` | `LogisticRegression` |  |
| 线性 | `logistic` | `logistic_regression_l2` | `LogisticRegression` |  |
| 线性 | `logistic` | `logistic_regression_elasticnet` | `LogisticRegression` |  |
| 线性 | `linear_margin` | `linear_svm` | `LinearSVC` |  |
| 线性 | `linear_margin` | `sgd_classifier` | `SGDClassifier` |  |
| 线性 | `linear_margin` | `ridge_classifier` | `RidgeClassifier` | ✔ |
| 线性 | `linear_margin` | `perceptron` | `Perceptron` |  |
| 线性 | `linear_margin` | `passive_aggressive` | `SGDClassifier` |  |
| 线性 | `discriminant` | `lda` | `LinearDiscriminantAnalysis` | ✔ |
| 线性 | `discriminant` | `qda` | `QuadraticDiscriminantAnalysis` |  |
| 线性 | `naive_bayes` | `naive_bayes_gaussian` | `GaussianNB` | ✔ |
| 线性 | `naive_bayes` | `naive_bayes_bernoulli` | `BernoulliNB` |  |
| 树 | `single_tree` | `decision_tree` | `DecisionTreeClassifier` | ✔ |
| 树 | `bagging` | `random_forest` | `RandomForestClassifier` | ✔ |
| 树 | `bagging` | `extra_trees` | `ExtraTreesClassifier` |  |
| 树 | `bagging` | `bagging_tree` | `BaggingClassifier` |  |
| 树 | `boosting` | `adaboost` | `AdaBoostClassifier` |  |
| 树 | `boosting` | `gradient_boosting` | `GradientBoostingClassifier` |  |
| 树 | `boosting` | `hist_gradient_boosting` | `HistGradientBoostingClassifier` | ✔ |
| 树 | `boosting` | `xgboost` | `XGBClassifier`（可选） |  |
| 树 | `boosting` | `catboost` | `CatBoostClassifier`（可选） |  |

## 回归：18 个模型

| 模型组 | 模型族 | 键 | 估计器 | 快速 |
|---|---|---|---|:---:|
| 线性 | `linear` | `linear_regression` | `LinearRegression` |  |
| 线性 | `linear` | `ridge_regression` | `Ridge` | ✔ |
| 线性 | `linear` | `lasso_regression` | `Lasso` |  |
| 线性 | `linear` | `elasticnet_regression` | `ElasticNet` |  |
| 线性 | `linear` | `elasticnet_cv_regression` | `ElasticNetCV` |  |
| 线性 | `linear` | `pls_regression` | `PLSRegression` |  |
| 线性 | `linear` | `huber_regression` | `HuberRegressor` |  |
| 线性 | `linear` | `ransac_regression` | `RANSACRegressor` |  |
| 线性 | `linear` | `kernel_ridge_regression` | `KernelRidge` |  |
| 线性 | `kernel` | `svr_regression` | `SVR` | ✔ |
| 树 | `single_tree` | `decision_tree_regressor` | `DecisionTreeRegressor` | ✔ |
| 树 | `bagging` | `random_forest_regressor` | `RandomForestRegressor` | ✔ |
| 树 | `bagging` | `extra_trees_regressor` | `ExtraTreesRegressor` |  |
| 树 | `boosting` | `adaboost_regressor` | `AdaBoostRegressor` |  |
| 树 | `boosting` | `gradient_boosting_regressor` | `GradientBoostingRegressor` |  |
| 树 | `boosting` | `hist_gradient_boosting_regressor` | `HistGradientBoostingRegressor` | ✔ |
| 树 | `boosting` | `xgboost_regressor` | `XGBRegressor`（可选） |  |
| 树 | `boosting` | `catboost_regressor` | `CatBoostRegressor`（可选） |  |

## 可选估计器

| 额外依赖 | 安装 | 是否配置了默认模型？ |
|---|---|:---:|
| XGBoost | `pip install 'featranker[xgboost]'` | ✔ |
| CatBoost | `pip install 'featranker[catboost]'` | ✔ |

缺失或损坏的可选库只会跳过受影响的模型。每个被跳过的模型会产生一条警告和一条结构化的初始化失败。

> [!WARNING]
> **已知问题（CatBoost）：** CatBoost 1.2.8 的估计器没有定义 `__sklearn_tags__`。在 scikit-learn 1.7 上，对 CatBoost 模型的每次评分器调用都会发出 `DeprecationWarning`，提示这在 scikit-learn 1.8 中会变成错误。出现这种情况时，CatBoost 模型会出现在 `failures` 中，其他模型仍会排名。如果你需要 CatBoost 模型，请在 scikit-learn < 1.8 下安装 `featranker[catboost]`。
