# 报告

[English](../report.md) · 简体中文

[手册](README.md) | [快速入门](getting-started.md) | [参考](reference.md)

`rank_features()` 返回一个 [`Report`](reference.md#report)（`dict` 的子类），它保留每个模型的原始证据，并且只用排名来构建共识排名。命令行会把同样的结构写成 JSON。

<a id="reading-the-report"></a>

## 阅读报告

请按顺序检查以下几点。`featranker.summarize(report)` 会运行同样的检查，并以结构化发现的形式返回；见[汇总报告](guide/selection.md#汇总报告)。

**1. 哑基线门控是否生效？** `baseline_score` 是一个忽略特征的哑模型的得分，即哑基线（dummy baseline）得分。如果它是 `None`，且 `failures` 中有 `dummy_baseline` 的条目，说明门控已关闭：每个参与排名的模型都有 `in_consensus: True`，无论它是否胜过哑基线。对这样的共识要格外谨慎。

**2. 有足够多的模型学到东西吗？** 门控生效时，把每个模型的 `evaluation_score` 与 `baseline_score` 比较。胜过它的模型有 `in_consensus: True` 并参与投票。门控关闭时跳过这一比较：此时的投票不保证胜过哑基线。如果没有模型投票，`consensus` 为空：可能是特征无法预测目标，也可能是评估集太小。

**3. 有失败的部分吗？** `failures` 中的任何模型都被跳过了。读取 `stage` 和 `message` 了解原因。

**4. 阅读共识排名。** `consensus` 按重要性从高到低排序。排名 1 最重要。

每个模型族投一票。参与投票的模型按 `family` 分组（例如四个逻辑回归构成一个模型族）。某个模型族对某个特征组的排名是其成员排名的中位数，共识排名则综合这些模型族的排名。因此有五个成员的模型族与只有一个成员的模型族分量相同。你自己的模型各自是独立的模型族，除非 `FeatureRanker(families=...)` 映射了它们（见[你自己的模型](guide/custom-models.md#你自己的模型)）；因此未映射的近乎相同的自定义模型会压过其他类型的模型。

| 字段 | 如何解读 |
|---|---|
| `median_rank` | 主要排名：各模型族排名的中位数；个数为偶数时取中间两个的平均值。只有一两个投票的模型族时，它几乎无法防范某个模型族的异常排名。 |
| `mean_rank` | 用于打破 `median_rank` 的并列。与 `median_rank` 差距很大，说明少数模型族对该组的排名差异极大。 |
| `rank_std` | 各模型族对该组位置的分歧程度。接近 0 表示意见一致。它不衡量抽样不确定性：即使各模型族一致，换一个评估集也可能让某组的位置变化。 |
| `n_families` | 有多少个模型族投了票。少于 3 个时，共识只建立在很少几个独立视角上。 |
| `family_ranks` | 每个投票的模型族对该组的排名。用它查看哪些模型族主导共识，或与共识相左。 |
| `n_models` | 有多少个模型投了票。每个投票的模型都会对每个组排名，所以所有组的这个值相同。它衡量覆盖面而非置信度；`n_families` 才是独立视角数量的更好度量。 |
| `above_shadow_share` | 仅在开启[影子特征](guide/noise-and-evidence.md#影子特征)时出现。每个投票的模型族贡献其成员中平均重要性胜过该模型最强影子组的比例；此字段是这些比例的平均值。接近 1 表示几乎处处胜过打乱后的参照。它是相对的、描述性的，不是 p 值，也不能证明存在有用信号。 |
| `family_above_shadow` | 仅在开启影子特征时出现：模型族名称对应该模型族投票成员中胜过各自模型最强影子的比例，键按模型族排序。`above_shadow_share` 是这些值的平均值。见[模型族证据](guide/noise-and-evidence.md#模型族证据)。 |

**5. 查看排名背后的重要性。** 排名是相对的：它说明某组被打乱后对得分的损害超过了其他组被打乱后的损害，而不是说损害很大。对于你关心的某个组，请在几个模型中打开 `models[<name>]["importance"][<group>]`：

- `mean` 是该评估集上、用该评分器得到的平均得分下降。接近 0 或为负，表示打乱该组并没有明显损害得分。这并不证明模型忽略了该特征：相关特征可能替它顶上（见下面的注意事项），或者评分器对这种变化不敏感。
- `std` 是 `n_repeats` 次打乱中得分下降的离散程度。相对于 `mean` 离散程度很大，说明各次打乱的结果不一致。增加重复次数能让 `mean` 更精确，但不会缩小这个离散程度，两者也都不能说明排名在其他数据上是否成立。要检验这一点，请在不同的评估划分上重新运行。
- 开启影子特征时，`above_shadow` 说明 `mean` 是否胜过该模型的 `shadow_max`，即各影子组中最大的平均重要性。每个模型的 `shadow_importance` 保存影子组的 `values`、`mean` 和 `std`，供比较。

### 注意事项

- **相关特征会分摊功劳。** 如果两个特征携带相同的信息，打乱其中一个，另一个仍在，因此两者都可能显得不重要。把它们放进同一个 `feature_groups` 条目中一起排名；使用 `evidence=True` 时，`evidence.correlation` 会列出这样的特征对。见 scikit-learn 的[关于相关特征的说明](https://scikit-learn.org/stable/modules/permutation_importance.html#misleading-values-on-strongly-correlated-features)。
- **排名取决于评估数据和评分器。** 不同的划分或指标可能让相近的组调换顺序。把 `median_rank` 相近的组视为并列。
- **只在验证内部使用排名。** 用内层折的结果来挑选或舍弃特征，绝不要用最终的测试集。见[数据泄漏警告](../../README.zh-CN.md#-06--功能一览)。

<a id="resampled-reports"></a>

## 重采样报告

[`rank_resampled()`](guide/validation.md#重采样排名) 返回 `evaluation_mode: "resampled"` 的报告：

```text
{
    "schema_version": 2,
    "evaluation_mode": "resampled",
    "scoring": "neg_mean_absolute_error",
    "n_repeats": 10,
    "random_state": 0,
    "feature_groups": {"bmi": ["bmi"], "...": ["..."]},
    "provenance": {"featranker": "2.0.0", "...": "..."},
    "run": {
        "task": "reg",
        "group": "all",
        "fingerprint_scheme": 3,
        "data_sha256": "9f2c...",
        "cv": 5,                      # or the splitter's repr
        "splits_sha256": "41ab...",
    },
    "top_k": 3,
    "n_splits": 5,
    "splits": [
        {"split": 0, "n_train": 353, "n_eval": 89, "report": {...}},  # a normal report
    ],
    "stability": [
        {
            "feature_group": "bmi",
            "median_rank": 2.0,
            "min_rank": 1,
            "max_rank": 2,
            "split_ranks": [2, 1, 1, 2, 2],
            "n_splits_ranked": 5,
            "top_k_share": 1.0,
        }
    ],
    "failures": [],
}
```

每个 `splits[i]["report"]` 都是该划分的普通报告；按上面的指南阅读，或用 [`summarize()`](guide/selection.md#汇总报告)。对重采样报告本身调用 `summarize(report)` 会列出[划分层面的发现](guide/selection.md#汇总重采样报告)：失败的划分、没有门控或没有共识的划分、低于影子的组，以及影子检验的划分数过少。

如何阅读 `stability`（先按 `median_rank` 排序，再按 `top_k_share`（高者在前），最后按名称）：

| 字段 | 如何解读 |
|---|---|
| `split_ranks` | 该组在每个划分的已排序共识中的位置（1 = 第一），按划分顺序排列；该划分的共识为空时为 `null`。在 `median_rank` 和 `mean_rank` 上都并列的组共享较靠前的位置。 |
| `median_rank` | 在有排名的划分中位置的中位数。用它确定总体顺序。 |
| `min_rank`, `max_rank` | 出现过的最好和最差位置。范围很宽说明该组的位置取决于用了哪些行做评估。 |
| `top_k_share` | 该组位置不超过 `top_k` 的划分占已尝试划分的比例。失败的划分和共识为空的划分计为零。请先检查 `n_splits_ranked` 和失败信息：中间的比例可能反映排名缺失、排名变化，或两者兼有；没有固定的区间能确立统计不确定性。 |
| `n_splits_ranked` | 有多少个划分产生了共识。每个组的这个值相同。 |
| `above_shadow_share` | 仅在开启影子特征时出现：该组各划分的 `above_shadow_share` 之和除以 `n_splits`。失败的划分、共识为空的划分，或共识中没有该组一行的划分计为 0（与 `shadow_hits` 相同），因此十个划分中只有一次侥幸，最多得 0.1。当每个划分都有共识时，它就是各划分的平均值。 |
| `shadow_hits` | 仅在开启影子特征时出现：该组的共识 `above_shadow_share` 大于 0.5 的划分个数。共识中没有该组一行的划分算作未命中。 |
| `shadow_p_value` | 仅在开启影子特征时出现：在概率为 0.5 的 `n_splits` 次试验中，至少 `shadow_hits` 次命中的单侧二项概率。这是未校准的参考值：各划分相互重叠，且对任意估计器而言 0.5 的零假设并未成立。见[命中检验](guide/noise-and-evidence.md#影子命中检验)。 |
| `shadow_q_value` | 仅在开启影子特征时出现：对所有组用 Benjamini-Hochberg 方法调整后的 `shadow_p_value`。它同样只是参考值，不是经过校准的错误发现率。 |
| `family_above_shadow_share` | 仅在开启影子特征时出现：模型族名称对应该模型族各划分 `family_above_shadow` 之和除以 `n_splits`，针对至少在一个划分中投过票的每个模型族。该模型族没有投票、失败或为空的划分计为 0（与 `shadow_hits` 相同）。键按模型族排序。与共识行中的情况不同，只有每个划分都由同样的模型族投票时，这些值的平均值才等于稳定性中的 `above_shadow_share`。 |
| `shadow_families` | 仅在开启影子特征时出现：`family_above_shadow_share` 严格大于 0.5 的模型族个数。`ConsensusSelector(min_shadow_families=N)` 保留至少有 `N` 个的组。 |

开启影子特征时，报告还有顶层的 `shadow_test`：`method`（`"binomial"`）、`hit`（`"above_shadow_share > 0.5"`）、`null_probability`（0.5）、`correction`（`"benjamini-hochberg"`）、`n_trials`（等于 `n_splits`）、`min_p_value`（`0.5 ** n_splits`，检验能给出的最小 p 值；使用 `cv=5` 时为 0.03125，所以请使用 10 个或更多划分）、`calibrated`（始终为 `false`）、`experimental`（始终为 `true`：基于这些 q 值的 `max_shadow_q` 规则是实验性的）以及 `note`（一句话，说明这些值是二项参考值，对任意估计器或相互重叠的划分，其零假设和错误发现率控制并未成立）。请把 p 值和 q 值当作参考值，而不是显著性。

在每个划分内部，`rank_std` 衡量的仍是模型族之间的分歧，而不是划分之间的分歧；划分之间的变化由 `min_rank`、`max_rank` 和 `top_k_share` 体现。划分很少时（例如 `cv=3`），这些数字比较粗糙。每个划分也都用同一份数据，所以这里排名稳定并不保证在新数据上也稳定。

`failures` 包含每个划分的失败，每条都带 `split` 索引。完全失败的划分以 `"model": null` 和 `"stage": "split"` 出现。

<a id="structure"></a>

### 描述性与实验性

每个 `summarize()` 发现都有 `basis` 和 `scoring`（报告的评分器名称）。排名、模型族支持度、消融曲线以及建立在它们之上的发现是 `"descriptive"`：它们描述的是这些模型在这些行上的表现。依赖影子 p 值和 q 值的发现是 `"experimental"`：这些值未经校准，也不是显著性检验（目前只有 `insufficient_splits`）。`models` 的每个条目记录 `"class"`，即已拟合估计器的类名（例如 `"Ridge"`），`ablate()` 会将它与排名器中同名模型的类对照检查。新的报告还会记录 `qualified_class`（模块与限定类名），因此不同模块中同名的类可以区分。没有此键的报告仍保留类名检查。

### 模型家族意见不一致时

`Report.summary()` 和 `summarize(report)` 可能同时在 `below_shadow` 和 `family_disagreement` 中列出同一个组。该组的总体 `above_shadow_share` 必须严格小于 0.5，且 `family_above_shadow_share` 中至少有 2 个家族的占比严格大于 0.5。总体占比恰好为 0.5 时可以通过总体选择规则，单个家族的占比恰好等于此值时则不计入支持票。

例如，每次划分都由相同的家族投票，各家族的占比分别为 0.75、1、0 和 0 时，总体占比为 0.4375。新提示的 `evidence["groups"]` 将标记的组名映射到总体占比和支持该组的家族名称及其占比。提示要求重采样证据完整、基线筛选有效、报告中没有失败记录，且 `shadow_families` 与支持家族数一致。没有提示也可能是证据不足。

摘要会逐次核对各划分的投票和记录的占比。某个家族在某次划分中未投票时，该家族在此划分中的贡献按零计算。某组的投票缺失、重复或不一致时，提示会略过该组。

这一现象无法确认交互作用或统计显著性。请在独立样本上[比较加入和去掉这些组的效果](guide/selection.md#在留出数据上检验标记的组)。排序、特征选择和匿名导出 `share_summary()` 均保持不变。详见[合成数据验证](calibration.md)和[留出集结果](realdata.md)。

## 结构

每个报告都有顶层的 `schema_version`，所有 2.x 报告均为 `2`。它由生成报告的代码写入，因此不依赖 `provenance`；当它不是 2 时 `ablate()` 会发出警告，并且对带有类别列的内置模型 1.x 报告，使用 1.x 所用的稠密独热编码预处理来做消融。

这些键的 JSON Schema 随包提供，为 `featranker/report.schema.json`；见[报告模式](api.md#report-schema)。

`evaluation_mode` 始终是 `"held_out"`。它指明工作流（在传给 `rank_features()` 的数据上评分）；FeatRanker 无法检查这些数据是否真的与训练数据分开。

每个报告都有 `run` 块（在 `provenance` 之后）：`task`、`group`、`fingerprint_scheme`（新拟合用方案 `3`，在转换为浮点数前保留整数特征的精确值，仍可核对旧方案 2 和 1，缺少该键时按方案 1 处理）、`data_sha256`，以及：对 `rank_features()` 还有 `train_data_sha256`（对 1.12 之前序列化的排名器为 `null`）；对 `rank_resampled()` 则改为 `cv` 和 `splits_sha256`，每个划分的报告带有自己的 `run`。当 `feature_groups="auto"` 选择了分组（`ConsensusSelector`、`--feature-groups auto`）时，`run["auto_groups"]` 为 `{"threshold": ..., "method": "spearman-complete-linkage"}`；否则该键不存在。见[比较运行](guide/selection.md#比较运行)。

当 `shadows=True` 时，报告还有顶层的 `shadows: true`、`shadow_seed` 和 `shadow_mode`（`"joint"` 或 `"independent"`；重采样报告增加 `shadow_test` 块，其稳定性行增加 `shadow_hits`、`shadow_p_value`、`shadow_q_value`、`family_above_shadow_share` 和 `shadow_families`）；每个模型增加 `shadow_importance` 和 `shadow_max`；每个重要性条目增加 `above_shadow`；每个共识行增加 `above_shadow_share` 和 `family_above_shadow`。不使用影子时，这些键都不会出现。

当 `missing="impute"` 时，报告有顶层的 `missing` 块：`policy`（`"impute"`）、`strategy`（`"median"`）和 `train_counts`（每个特征名称对应其训练缺失值的个数）。重采样报告在每个划分的报告中带有它，按该划分的训练行计数。默认的 `missing="error"` 时没有 `missing` 键。见[缺失值](guide/data.md#缺失值)。

当数据含有类别列（`categorical="auto"` 或名称列表）时，报告有顶层的 `categorical` 块：`columns`（类别特征名称）、`train_levels`（名称对应从训练行学到的水平数，包含缺失值水平）和 `unseen_eval`（名称对应得到共享的“未见过”编码的评估值个数）。重采样报告在每个划分的报告中带有它，按该划分的训练行学习。没有类别列时没有 `categorical` 键。见[类别特征](guide/data.md#类别特征)。

当 `model_input="dataframe"` 时，报告（以及每个重采样划分的报告）有 `"model_input": "dataframe"`；默认的 `"array"` 模式下该键不存在。见[按名称选择列](guide/custom-models.md#按名称选择列)。

当使用了任何[样本权重](guide/data.md#样本权重)时，报告（以及每个重采样划分的报告）有 `"sample_weight": {"train": bool, "eval": bool}`，说明是否给了训练权重和评估权重；没有权重时该键不存在。无法接受权重的模型会在 `failures` 中有一个条目，其 stage 为 `"fit"`，`error_type` 为 `"SampleWeightNotSupported"`。相关性证据和 SHAP 汇总仍不加权。

使用 [`max_samples`](guide/performance.md#更少的评估行max_samples) 时，报告有顶层的 `max_samples`（按给定值），并且对 `rank_features()`（以及每个重采样划分的报告）有 `n_eval_rows`，即实际评分的评估行数；不使用时这两个键都不出现。`run["data_sha256"]` 仍涵盖传入的所有评估行。

使用 [`fit()` 上的 `max_samples`](guide/performance.md#大数据)（或 `rank_resampled()`、`ConsensusSelector` 和命令行上的 `max_train_samples`）时，`run` 块增加 `n_train_rows`（拟合模型所用的训练行数）、`train_max_samples`（按给定值，一个普通数字）、`train_random_state`（给了随机种子时）和 `train_rows_sha256`（已排序行索引的 SHA-256；`ablate()` 拒绝行哈希不同的排名器）。`rank_resampled()` 的划分报告的 `run` 也有这些（用该划分的随机种子）；重采样报告本身有顶层的 `max_train_samples`，按给定值。使用 `max_categories` 时，`run` 增加 `max_categories`（重采样报告的 `run` 中也有）。不使用这些选项时，这些键都不出现；`run["train_data_sha256"]` 始终涵盖传给 `fit()` 的每一个训练行，所以 `ablate()` 接受该报告，并在同样抽样的行上重新拟合。使用 `fit(max_samples=)` 时，`missing.train_counts` 和 `categorical.train_levels` 是在样本上计数的，而不是在传入的所有行上。

使用 `shuffle="within_groups"` 或 `"circular"`（见[打乱存在依赖的行](guide/validation.md#打乱存在依赖的行)）时，报告（以及每个重采样划分的报告）有顶层的 `"shuffle"`，取该值；默认的 `"rows"` 时该键不存在。

使用 `shuffle="within_groups"` 时，`rank_features()` 还会记录 `constant_within_groups`，位于 `shuffle` 之后：在评分行上（`max_samples` 之后），其每一列在每个打乱分组内都是常量（缺失值也算一个值）的特征组的已排序名称。在这种打乱下，它们的重要性按构造为 0。没有符合的组时列表为空，非空列表还会发出 `UserWarning`。其他模式下该键不存在。重采样运行的每个划分报告带有自己的列表，重采样报告本身在 `shuffle` 之后有顶层的 `constant_within_groups`（仅在 `shuffle="within_groups"` 时）：各划分列表的已排序并集，没有时为 `[]`。对于列表非空的留出报告或重采样报告，`summarize()` 会增加一条 `constant_within_groups` 警告；对重采样报告，它会指明每个组在哪些划分中是常量。见[打乱存在依赖的行](guide/validation.md#打乱存在依赖的行)。

<a id="ablation"></a>

[`FeatureRanker.ablate()`](guide/selection.md#消融曲线) 返回的报告（或命令行用 `--ablate` 写出的报告）多一个顶层键 `ablation`；其他每个键都是它所依据报告的副本，不使用 `ablate()` 时该键不存在。

```text
"ablation": {
    "scoring": "r2",                  # scorer used for the curve
    "models": ["ridge", "random_forest"],   # the voting models that were refit
    "baseline_score": -0.01,          # first available refit dummy score, or null
    "n_groups": 10,                   # consensus groups; the largest possible k
    "fingerprint_scheme": 3,          # scheme of data_sha256 and weights_sha256
    "data_sha256": "9f2c...",         # fingerprint of X_eval and y_eval
    "weights_sha256": None,           # of eval_sample_weight; null without
    "n_eval_rows": 133,
    "same_holdout": True,             # X_eval, y_eval (and weights) identical to the ranking's, row order included; false is not "new rows"
    "paired_models": ["ridge", "random_forest"],   # scored at every k, in report order
    "curve": [
        {
            "k": 2,
            "feature_groups": ["s5", "bmi"],   # the top-k consensus groups, in order
            "n_features": 2,                   # columns they hold
            "scores": {"ridge": 0.31, "random_forest": 0.17},   # null where the model failed
            "median_score": 0.24,              # median of the non-null scores; null if none
            "n_models_scored": 2,              # non-null scores in this row
            "paired_median_score": 0.24,       # median over paired_models; null if none
        }
    ],
    "failures": [{"model": "pls_regression", "stage": "fit", "message": "...", "k": 1}],
}
```

得分是模型在作为 `X_eval` 传入的数据上的得分，越高越好。`fingerprint_scheme` 是 `data_sha256` 和 `weights_sha256` 的方案（始终是当前方案，不论报告用哪个方案排名）。`baseline_score` 是各次重新拟合本身得到的哑模型得分，在 `X_eval` 的每一行上用 `scoring` 中指明的评分器计算，因此可能与报告自己的 `baseline_score` 不同。块中保留首次成功的哑模型得分，全部失败时为 `null`。各个子集得分不同时，每行另有 `baseline_score`，该行的值优先，即便为 `null`。哑模型失败也会记入 `failures`。`paired_median_score` 在每个 `k` 上比较同样的模型；当 `n_models_scored` 变化时，`median_score` 则不是。消融的 `failures` 条目有 `model`、`stage`（`"fit"` 或 `"ranking"`）、`message` 和 `k`，没有 `error_type`；它们与报告自己的 `failures` 分开。所有数字都是有限值或 `null`。

<a id="several-scorers"></a>

使用[多个评分器](guide/models-and-scoring.md#多个指标)（`scoring=["r2", "neg_mean_absolute_error"]`）时，`scoring` 指明主评分器，报告增加 `secondary_scoring`（其余名称，按顺序）和 `secondary_baseline_scores`（名称对应已拟合哑模型的得分，无法评分时为 `null`）。每个模型增加 `secondary`：对每个次要评分器给出 `{"evaluation_score": ..., "importance": {group: {"mean": ..., "std": ...}}}`，它在与主 `importance` 相同的置换副本上计算；如果该评分器对该模型失败则为 `null`（模型仍参与排名，并在 `failures` 中增加一条 stage 为 `"evidence"`、指明该评分器的条目）。`consensus`、`stability`、影子以及其他一切都只使用主评分器。重采样报告在顶层有 `secondary_scoring`，在每个划分的模型中有 `secondary`。只有一个评分器时，这些键都不出现。

使用 `evidence=True` 时，每个模型还有 `train_score` 和 `overfit_gap`（无法计算训练得分时为 `null`，并在 `failures` 中增加一条 stage 为 `"evidence"` 的条目），报告有顶层的 `evidence` 块，SHAP 能解释的模型有 `shap`。不使用 `evidence` 时，这些键都不出现。见[证据](guide/noise-and-evidence.md#证据)。

```text
{
    "models": {
        "ridge": {
            # ... the keys above, plus:
            "train_score": 0.55,
            "overfit_gap": 0.16,          # train_score - evaluation_score
            "shap": {                     # only when shap is installed and supports the model
                "explainer": "linear",    # or "tree"
                "groups": {
                    "bmi": {"mean_abs": 21.4, "direction": 1.0},
                    "segment": {"mean_abs": 3.2, "direction": None},  # multi-column group
                },
            },
        }
    },
    "evidence": {
        "correlation": {
            "method": "spearman",
            "data": "train",
            "threshold": 0.5,
            "pairs": [{"groups": ["s1", "s2"], "rho": 0.87}],   # sorted by |rho|
        },
        "shap": {
            "available": True,        # {"available": False} when shap is missing or older than 0.49
            "n_rows": 133,            # evaluation rows explained (at most 1000)
            "unsupported": [{"model": "knn", "reason": "InvalidModelError: ..."}],
        },
    },
}
```

`mean_abs` 位于解释器的输出尺度上，这可能是链接尺度而不是预测尺度（例如线性模型的线性预测值，`PoissonRegressor` 的对数单位），因此应在同一个模型的各组之间比较，而不是跨模型比较。对于多列组、常量特征和多分类模型，`direction` 为 `null`；对于二分类，被解释的输出是正类（按排序后的第二个标签）。对于线性模型，当系数不为零时，`direction` 是系数的符号（+1 或 -1），即使 `mean_abs` 接近 0 也是如此；系数为零时则为 `null`。

```text
{
    "schema_version": 2,
    "evaluation_mode": "held_out",
    "scoring": "neg_mean_absolute_error",
    "n_repeats": 20,
    "random_state": 42,
    "feature_groups": {
        "segment": ["segment_red", "segment_blue", "segment_other"]
    },
    "baseline_score": -14.7,
    "provenance": {
        "featranker": "2.0.0",
        "python": "3.13.1",
        "numpy": "2.2.0",
        "scikit-learn": "1.7.1",
    },
    "run": {
        "task": "reg",
        "group": "tree",
        "fingerprint_scheme": 3,
        "data_sha256": "9f2c...",         # evaluation data
        "train_data_sha256": "c07e...",   # data passed to fit()
    },
    "models": {
        "random_forest_regressor": {
            "family": "bagging",
            "evaluation_score": -8.2,
            "in_consensus": True,
            "params": {"n_estimators": 200, "max_depth": None},
            "components": {},                 # nested estimators: {param name: class name}
            "importance": {
                "segment": {
                    "values": [1.1, 1.3],
                    "mean": 1.2,
                    "std": 0.1,
                    "rank": 1,
                }
            },
        }
    },
    "consensus": [
        {
            "feature_group": "segment",
            "median_rank": 1.0,
            "mean_rank": 1.0,
            "rank_std": 0.0,
            "n_models": 1,
            "n_families": 1,
            "family_ranks": {"bagging": 1.0},
        }
    ],
    "failures": [],
}
```

## 排名

- 原始重要性数值始终是各模型自己的，绝不会被平均进主共识排名。
- 平均重要性完全相等的组共享最小的排名。组名保证输出顺序是确定的。
- 每个投票模型的排名先在其模型族内合并（取中位数），再跨模型族合并：`median_rank`、`mean_rank` 和 `rank_std` 分别是各模型族排名的中位数、平均值和总体标准差。
- 内置模型族列在[模型](models.md)中。通过 `models=` 传入的每个模型都是其自己的模型族，除非 `families={model_name: family}` 映射了它，所以使用你自己的模型时，每个未映射的模型都单独投票，几个近乎相同的模型就可能压过其他类型的模型。报告中每个模型的 `family` 字段保存所使用的模型族。
- 共识按 `median_rank` 排序，其次按 `mean_rank`，再次按组名。

## 哑基线

- `baseline_score` 是默认的 `DummyClassifier()` 或 `DummyRegressor()` 在同样的训练数据上拟合、并用同一评分器评分得到的评估得分。
- 只有当模型的 `evaluation_score` 严格大于 `baseline_score` 时（scikit-learn 评分器是越高越好），它才有 `in_consensus: True`。处于或低于基线的模型留在 `models` 中，但不参与 `consensus` 的投票。
- 如果没有模型胜过基线，`consensus` 是空列表并发出 `UserWarning`；不会抛出异常。
- 如果基线无法拟合或评分，`baseline_score` 为 `None`，每个模型都有 `in_consensus: True`，并且 `failures` 增加一条模型为 `dummy_baseline` 的条目。

## 失败

- 失败条目包含 `model`、`stage`、`error_type` 和 `message`。stage 有 `initialization`、`fit`、`ranking`，以及（使用 `evidence=True` 时）`evidence`，和（使用 `shadows=True` 时）`shadows`。`evidence` 失败不影响该模型的排名。`shadows` 失败（`error_type` 为 `ShadowColumnsDropped`）表示自定义模型中的某个 `ColumnTransformer`（也包括嵌套在 `Pipeline` 或另一个 `ColumnTransformer` 中的）忽略了某些影子列，或者无法验证模型使用了哪些列（scikit-learn 的私有属性与预期不符、元估计器包装了列选择器，或者带有函数的 `FunctionTransformer`，或 scikit-learn 未定义的转换器，可能丢弃列）：该模型保留其重要性和排名投票，但在该报告中没有影子证据（见[按名称选择列](guide/custom-models.md#按名称选择列)）。
- 失败的模型不会有零值占位，也不进入共识。
- 如果没有任何模型能拟合，`fit()` 会抛出异常；如果每个模型的排名都失败，`rank_features()` 会抛出异常。

## 来源与可复现性

分享前请检查报告。程序在写入参数、计算参数哈希和比较模型前，会略过名称中可识别的凭据字段，如 `api_key`、`password`、`access_token`、`secret` 和 `credentials`，包括嵌套参数和字典中的同类字段。凭据参数的所有下级字段（如 `credentials__value`）也会被隐藏。异常信息、列名、自定义字段和旧文件仍可能含有敏感信息。请在模型参数之外管理凭据。

- `provenance.optional_packages` 以 `name==version` 字符串列出已安装的可选包，不表示该次运行使用了所有这些包。
- `run.scorer_origin` 标记主评分器的来源（`sklearn` 或 `callable`）。函数名相同无法证明实现相同。`run.registry_sha256` 标识加载的内置模型配置，自定义模型使用 `null`。
- 评估抽样时，`run.eval_rows_sha256` 标识实际评分行的有序位置。抽样覆盖全部行时为 `null`。重采样报告把该字段保存在各划分中。解读时请同时核对完整数据指纹。以上字段在旧报告中均可缺省。
- `provenance` 记录已安装的 `featranker` 版本（包未安装时为 `None`），以及 Python、NumPy 和 scikit-learn 的版本。
- `run` 记录预设以及数据和划分的指纹，因此可以检查两个报告是否有相同的输入；见[比较运行](guide/selection.md#比较运行)。
- 每个模型的 `params` 是其已拟合估计器的 `get_params(deep=True)`，仅限于字符串、整数、布尔值、`None` 和有限浮点数。嵌套的估计器对象被省略，而 `ridge__alpha` 这样的管道条目仍然保留。NumPy 的数值和布尔标量、子类以及枚举按普通 Python 类型记录（`ablate()` 同时比较类型和值，所以 `1` 和 `1.0` 不同）；其他值（列表、数组、可调用对象，例如 `ColumnTransformer` 的列选择器）交给 `param_hashes`。
- 每个模型的 `param_hashes` 把 `params` 未保存的每个 `get_params(deep=True)` 参数映射到其值的规范描述的 SHA-256（列表按顺序，字典和集合按排序后的项，任意子类的数组按 dtype（原生字节序）、形状和字节（掩码数组还包括其掩码和填充值；记录数组包括其字段），稀疏矩阵按其 CSR 的 data、indices 和 indptr（非 2-D 的：坐标和数据），pandas 对象按值、标签和索引，NumPy 随机生成器按状态，任意子类的字典同样处理，可调用对象（函数、方法、ufunc）按模块和限定名称，估计器按类（在列表、字典或 partial 内时还按它们自己的 `get_params(deep=False)`；`__mp_main__` 写作 `__main__`）；其他对象以及无法描述的值仅按类型）。`ablate()` 像对待 `params` 一样比较它，因此调换顺序的管道步骤、不同的 `ColumnTransformer` 选择器或另一个 `class_weight` 会抛出 `ValueError`。没有它的报告不会对这些值做检查。
- 每个模型的 `components` 把 `get_params(deep=True)` 中每个取值为估计器的条目名称映射到其类名（`{"ridge": "Ridge"}`；没有时为 `{}`），这样 `ablate()` 就能区分被替换的组件与参数相同的组件。
- 报告是有效的严格 JSON。
- `random_state` 控制置换的可复现性。估计器自身的随机性仍由各估计器自己决定。
