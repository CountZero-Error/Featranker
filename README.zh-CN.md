<div align="center">

<a id="featranker"></a>

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/featranker-banner.svg" alt="FEATRANKER 2.3.0 版本，特征排名手册：可检验的特征排名。留出数据、哑基线、单一共识。" width="100%">

<p>对模型所依赖的特征组进行排名，并在留出数据上对照哑基线（dummy baseline）加以检验。</p>
<p>
  <a href="https://pypi.org/project/featranker/"><img src="https://img.shields.io/pypi/v/featranker?style=for-the-badge&logo=pypi&logoColor=FFB000&label=pypi&labelColor=1C1B19&color=FFB000" alt="PyPI"></a><a href="https://pypi.org/project/featranker/"><img src="https://img.shields.io/badge/python-%E2%89%A53.10-FFB000?style=for-the-badge&logo=python&logoColor=FFB000&labelColor=1C1B19" alt="Python"></a><a href="https://github.com/CountZero-Error/Featranker/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/CountZero-Error/Featranker/tests.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=FFB000&label=tests&labelColor=1C1B19&color=FFB000" alt="Tests"></a><a href="https://github.com/CountZero-Error/Featranker/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-FFB000?style=for-the-badge&labelColor=1C1B19" alt="MIT License"></a>
</p>
<p>
  <a href="https://github.com/CountZero-Error/Featranker/blob/main/README.zh-CN.md#-01--安装"><b>01 安装</b></a> &nbsp;│&nbsp;
  <a href="https://github.com/CountZero-Error/Featranker/blob/main/README.zh-CN.md#-02--快速入门"><b>02 快速入门</b></a> &nbsp;│&nbsp;
  <a href="https://github.com/CountZero-Error/Featranker/blob/main/README.zh-CN.md#-03--10-分钟实践流程"><b>03 实践流程</b></a> &nbsp;│&nbsp;
  <a href="https://github.com/CountZero-Error/Featranker/blob/main/README.zh-CN.md#-04--工作原理"><b>04 工作原理</b></a> &nbsp;│&nbsp;
  <a href="https://github.com/CountZero-Error/Featranker/blob/main/README.zh-CN.md#-07--文档"><b>07 文档</b></a> &nbsp;│&nbsp;
  <a href="https://github.com/CountZero-Error/Featranker/releases"><b>发布</b></a>
</p>

[English](https://github.com/CountZero-Error/Featranker/blob/main/README.md) · 简体中文

</div>

**仅做维护。** 2.3.0 是最后一个计划中的功能版本。今后仅在出现严重的计算或逻辑错误、安全漏洞或依赖项破坏兼容性时发布补丁，没有固定的发布周期。

FeatRanker 训练多个模型，在**独立的**评估数据上测量置换重要性（permutation importance），并把每个模型的排名合并为一个共识排名。内置 **40 个模型**（22 个分类、18 个回归），也可以使用你自己的 scikit-learn 估计器和管道（Pipeline）。可选的随机打乱影子特征可显示哪些特征组胜过纯噪声。

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/zh-why-featranker.svg" alt="" width="100%">

## ⟡ 为什么选择 FeatRanker

<table>
  <tr>
    <td width="33%" valign="top"><h4>▸ 设计上即留出评估</h4> <code>fit()</code> 接收训练数据，<code>rank_features()</code> 接收独立的评估集。</td>
    <td width="33%" valign="top"><h4>▸ 语义特征组</h4> 独热编码或相关的列一起置换。</td>
    <td width="33%" valign="top"><h4>▸ 共识排名</h4> 汇总<i>排名</i>，每个模型族一票。</td>
  </tr>
  <tr>
    <td width="33%" valign="top"><h4>▸ 哑基线门控</h4> 只有严格优于哑基线的模型才投票。</td>
    <td width="33%" valign="top"><h4>▸ 并行且可复现</h4> <code>n_jobs</code> 并行运行模型；设定随机种子后结果与串行一致。</td>
    <td width="33%" valign="top"><h4>▸ 可审计的报告</h4> 得分、重复置换重要性、版本来源和失败信息，均为严格 JSON。</td>
  </tr>
</table>

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/zh-01-install.svg" alt="" width="100%">

## ◆ 01 · 安装

```bash
pip install featranker
```

需要 **Python ≥ 3.10** 和 scikit-learn ≥ 1.5。可选附加项（extras）：

| 附加项 | 增加内容 | 安装 |
|---|---|---|
| `xgboost` | XGBoost 模型 | `pip install "featranker[xgboost]"` |
| `catboost` | CatBoost 模型 | `pip install "featranker[catboost]"` |
| `all` | 仅 XGBoost 和 CatBoost | `pip install "featranker[all]"` |
| `plot` | matplotlib，用于 `report.plot()` | `pip install "featranker[plot]"` |
| `shap` | 用于 `evidence=True` 的 SHAP 摘要（shap ≥ 0.49）；不包含在 `[all]` 中 | `pip install "featranker[shap]"` |

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/zh-02-quick-start.svg" alt="" width="100%">

## ◆ 02 · 快速入门

数据划分和预处理由调用方负责：先在训练数据上拟合，再在独立的评估集上排名。此示例可直接运行。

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

![快速入门示例的共识排名图](https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/consensus.png)

所示输出是在安装了 `xgboost` 和 `catboost` 附加项时得到的；仅安装核心包时树模型较少，因此 `n_models` 会更低。决策树的得分比哑基线差，因此它保留在报告中但没有投票；见[阅读报告](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/report.md#阅读报告)。

若要更快运行，`group="fast"` 每个模型族只拟合一个模型，约为模型数的三分之一（[详情](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/performance.md)）。真实数据的分类示例见[快速入门](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/getting-started.md#分类示例)。使用命令行：

```bash
featranker --task reg --train-data train.csv --eval-data eval.csv \
  --target target --scoring neg_mean_absolute_error --output report.json
```

> **提示。** NumPy 训练矩阵需要提供 `feature_names`；pandas DataFrame 会保留其列名。每个参数、自定义模型、`n_jobs`、命令行和输入约定，见[手册](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/README.md)。

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/zh-03-10-minute-recipe.svg" alt="" width="100%">

## ◆ 03 · 10 分钟实践流程

从排名到经过验证的子集，使用三个互不相交的行集合：训练集（拟合）、验证集（排名并选择 `k`）和测试集（最后只使用一次）。脚本在验证行上排名，检查支持度，根据验证集消融曲线选择 `k`，再用 `ablate()` 在测试行上对照全部特征验证所选的特征组。脚本可直接运行，且只使用 scikit-learn 模型（`group="fast"`）。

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

结果说明：

- 有五个模型投票，但 `summarize()` 表明若干特征组并列、三个在噪声范围内，因此第一名之后的顺序并不牢靠。
- 验证曲线包含 `k=10`（全部特征），选出了 `k=5`，这个选择在接触测试行之前就已固定。
- 在未触碰的测试行上，五个特征组的 r2 为 0.13，而全部十个为 0.15：这里选择**没有**胜过使用全部特征，唯一的收益是特征集更小。验证到测试的下降主要来自两个都很小的划分，部分来自在验证曲线上选择 `k` 带来的乐观偏差（见[消融曲线](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/selection.md#消融曲线)）。
- 报告测试集的数值，且不要因为它而改变选择，否则测试行就成了选择过程的一部分。
- 若要重新决定，请使用新的开发数据（或在训练行内做交叉验证），然后在未用过的行上再测试一次。

如果重采样报告中出现 `family_disagreement`，可以[比较加入标记组前后的子集](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/selection.md#在留出数据上检验标记的组)。示例还会用全部特征作为两种模型的对照，最终选择由你决定。

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/zh-04-how-it-works.svg" alt="" width="100%">

## ◆ 04 · 工作原理

```text
   fit()                 训练每个模型和一个哑基线（训练数据）
 ▸ rank_features()       在评估数据上为每个模型打分
 ▸ 打乱特征组            将每个特征组置换 n_repeats 次
 ▸ 每个模型的排名        重要性 = 得分下降；对特征组排名
 ▸ 哑基线门控            只有优于哑基线的模型才投票
 ▸ 每个模型族一票        近似重复的模型无法压过其余模型
 ▸ 共识                  每个特征组的中位数 / 平均排名
```

```text
importance = model_score - model_score_after_shuffling
```

每个模型使用相同的评分器；`evaluation_score` 是每个模型未打乱时的得分，`baseline_score` 是哑基线的得分，仅用于投票。内置线性模型被包装在只用训练数据拟合的 `StandardScaler` 管道中；树模型和你自己的模型按原样使用。

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/zh-05-when-to-use-featranker.svg" alt="" width="100%">

## ◆ 05 · 何时使用 FeatRanker

**适合的情形**

- 你想知道多个不同的模型依赖哪些特征组。
- 你想要一个可以检验的排名：模型族共识、哑基线、影子特征、`ablate()` 曲线。
- 你需要数据泄漏控制、语义特征组，以及可见的模型失败。

**不适合，或需谨慎解读的情形**

- **n 很小。** 只有几十行评估数据得出的排名大多是噪声；遇到并列和 `within_noise` 发现就该停下，或用 `rank_resampled()` 查看顺序变动有多大。
- **你需要因果结论。** 置换重要性描述的是已拟合模型如何使用某个特征，而不是改变该特征会发生什么。
- **你想要单个模型的重要性。** 共识是跨多个模型的；对单个模型请直接使用 scikit-learn 的 `permutation_importance`。
- **p 非常大且没有特征组。** 成本随组数增长；请对列分组、使用 `group="fast"`，或参阅[性能指南](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/performance.md)。
- **你打算仅凭 `min_shadow_share=0.5` 缩减真实数据的特征集。** 在[真实数据研究](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/realdata.md)中，该规则在某些数据集上只保留了 1% 的特征，并损失了留出得分；请通过嵌套交叉验证根据消融曲线选择 `k`。
- **你打算把影子 p 值或 q 值当作校准过的值。** 它们是实验性的；见[报告指南](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/report.md)和[基准测试](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/benchmark.md)，后者也展示了 FeatRanker 表现不佳之处。

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/zh-06-feature-map.svg" alt="" width="100%">

## ◆ 06 · 功能一览

| 我想要…… | 使用 | 指南 |
|---|---|---|
| 了解排名为何是这个样子 | `evidence=True` | [证据](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/noise-and-evidence.md#证据) |
| 为相关特征分组 | `auto_groups(X)`、`ConsensusSelector(feature_groups="auto")`、`--feature-groups auto` | [auto_groups](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/selection.md#用-auto_groups-为相关特征分组) |
| 衡量排名有多稳定 | `rank_resampled()` | [重采样排名](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/validation.md#重采样排名) |
| 查看哪些模型族胜过被打乱的影子特征 | `shadows=True`、`min_shadow_families` | [模型族证据](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/noise-and-evidence.md#模型族证据) |
| 检验排名靠前的特征组是否足够 | `ranker.ablate(...)`、`--ablate` | [消融曲线](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/selection.md#消融曲线) |
| 比较多次重复运行 | `run` 块、`summarize()` | [比较运行](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/selection.md#比较运行) |
| 在 Pipeline 内选择特征 | `ConsensusSelector` | [ConsensusSelector](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/selection.md#管道中的-consensusselector) |
| 对含缺失值的数据排名 | `missing="impute"` | [缺失值](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/data.md#缺失值) |
| 对文本或类别列排名 | `categorical="auto"` | [类别特征](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/data.md#类别特征) |
| 为行加权 | `sample_weight=`、`--sample-weight` | [样本权重](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/data.md#样本权重) |
| 为自定义模型提供有列名的输入 | `model_input="dataframe"` | [按名称提供列](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/custom-models.md#按名称选择列) |
| 用多个指标评分 | `scoring=["r2", ...]` | [多个指标](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/models-and-scoring.md#多个指标) |
| 兼顾分组或按时间排序的行 | `shuffle="within_groups"` 配合 `shuffle_groups=`，`"circular"` | [相依的行](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/validation.md#打乱存在依赖的行) |
| 在大数据上加快评估 | `max_samples=` | [更少的评估行](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/performance.md#更少的评估行max_samples) |
| 在大型训练数据上拟合 | `fit(max_samples=)`、`max_categories=` | [大数据](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/performance.md#大数据) |

> **重要。** 排名应放在验证的训练部分之内。在嵌套验证（nested validation）中，只在内层折上拟合和排名，并在最终评估之前保持外层测试折不被触碰；切勿使用外层折或最终测试集的排名来选择特征。[`ConsensusSelector`](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/selection.md#管道中的-consensusselector) 作为 `Pipeline` 的一个步骤替你完成这一点。

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/zh-07-docs.svg" alt="" width="100%">

## ◆ 07 · 文档

| 页面 | 内容 |
|---|---|
| [**快速入门**](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/getting-started.md)和[**概念**](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/concepts.md) | 第一次排名（回归与真实数据分类），以及排名是如何确定的 |
| [**指南**](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/README.md) | 模型与评分、自定义模型、数据、验证、噪声与证据、选择、性能 |
| [**命令行**](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/cli.md)、[**参考**](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/reference.md)和[**故障排查**](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/troubleshooting.md) | 所有标志、每个公开名称，以及常见错误和简短的常见问题 |
| [**报告**](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/report.md) | 阅读结果、重采样报告、报告结构、排名与失败规则 |
| [**模型**](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/models.md)和 [**API**](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/api.md) | 40 个内置模型和已知问题；公开 API、稳定性策略、发布 |
| [**基准测试**](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/benchmark.md)和[**真实数据研究**](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/realdata.md) | 在合成数据上与 Boruta 等方法的比较（包括表现不佳之处），以及真实数据集上的留出结果 |

英文版手册：[docs/README.md](https://github.com/CountZero-Error/Featranker/blob/main/docs/README.md)。

<details>
<summary>范围</summary>

`FeatureRanker` 不调参。它只对你标记为 `categorical` 的列编码，默认拒绝缺失值，除非使用 `missing="impute"`（在内置模型内部按每个划分做中位数插补），并且对目标只做一处改动：在内部把分类标签编码为 `0..n_classes-1`（见[用法](https://github.com/CountZero-Error/Featranker/blob/main/docs/zh-CN/guide/data.md#标签与数据处理)）。SHAP 摘要（`evidence=True`）不用于排名。`ConsensusSelector` 在验证内部进行特征选择，`rank_resampled()` 划分数据只是为了衡量稳定性。结果取决于评估样本、评分器、估计器、相关的预测变量以及置换设计。

</details>

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/zh-development.svg" alt="" width="100%">

## ⟡ 开发

```bash
git clone https://github.com/CountZero-Error/Featranker.git
cd Featranker
pip install -e '.[test]'
python -m pytest -q
```

<img src="https://raw.githubusercontent.com/CountZero-Error/Featranker/main/docs/assets/chapters/zh-license.svg" alt="" width="100%">

## ⟡ 许可证

以 [MIT 许可证](https://github.com/CountZero-Error/Featranker/blob/main/LICENSE)发布。

---

<div align="center">
<p><sub><code>■ END OF TAPE ■</code> &nbsp;│&nbsp; 作者 <a href="https://github.com/CountZero-Error">CountZero</a> &nbsp;│&nbsp; <a href="https://github.com/CountZero-Error/Featranker/blob/main/README.zh-CN.md#featranker">回到顶部 ↑</a></sub></p>
</div>
