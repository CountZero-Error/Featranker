# 基准测试

[English](../benchmark.md) · 简体中文

[手册](README.md) | [快速入门](getting-started.md) | [参考](reference.md)

在真实信号已知的合成数据上，把 FeatRanker 的选择器与常见特征选择器做可复现的比较。它检验这样一个说法：多模型族、留出、经影子检查的排名，比单模型选择器更可信；它既报告该说法成立之处，也报告其不成立之处。

代码位于 [`benchmarks/`](https://github.com/CountZero-Error/Featranker/tree/main/benchmarks)（不属于软件包，CI 不运行）；预先登记的结果在 `benchmarks/results/20261019.json` 中，除特别标注外，最后一节之外的每个数字都来自该文件。[看到结果后补充](#看到结果后补充2026-10-20)一节使用单独的文件 `benchmarks/results/20261020-posthoc.json`，不属于主要比较。

> [!NOTE]
> 2026-10-21：这里的 `min_shadow_share` 各行，是在重采样稳定性 `above_shadow_share` 只对有共识的划分取平均时算出的。FeatRanker 1.8 改为除以 `n_splits`（见[报告参考](report.md)），这会让许多划分没有共识的情形下该规则更严格；`max_shadow_q` 和模型族各行不受影响。本基准没有重新运行，因此对其数字的影响未经测量。

> [!NOTE]
> 2026-11-20：本基准在 FeatRanker 1.22.0（内部构建；作为 2.0 的一部分首次发布）上重新生成（提交 482b62d，固定版本与[复现](#复现)相同；总计 18.3 分钟），输出到 `benchmarks/results/20261120.json` 和 `20261120.md`。在两次运行共有的每张表中，选择指标与已记录的 20261019 运行完全一致（新运行增加了按模型族划分的表）。FeatRanker 各配置的每配置耗时慢了 9 到 33%（例如分类 hard 的 `featranker_q_all` 从 17.96 s 变为 23.90 s），总耗时从 15.4 分钟变为 18.3 分钟（+19%）；Boruta 慢了 9 到 13%，而 `permutation_rule` 和 `SelectByShuffling` 的变化范围是快 15% 到慢 4%。运行时机器还同时跑着其他测试，因此这不是对 FeatRanker 变慢的实际测量。下面的表仍然是 20261019 运行的表。因此，上面关于 `min_shadow_share` 的提醒（1.8 的变化）对这些选择指标已经得到测量：它们没有变化。

## 简要结论

- **误选。** 四种 FeatRanker 配置在全部 80 次运行中**没有选中任何噪声特征**。Boruta 在其 20 次运行中选中了 7 个噪声特征，置换规则选中了 5 个。只有 `SelectByShuffling` 也一个都没选，但它是靠漏掉大部分信号做到的。
- **回归。** `min_shadow_share=0.5` 在两种变体的全部 10 次运行中都找到了 5 个信号特征且没有噪声，Boruta 和置换规则也是如此（它们各自多选了一些噪声特征，见表格）。
- **分类：FeatRanker 落后。** Boruta 在每次运行中都找回了全部 5 个信号特征；FeatRanker 只找回其中的 0.44 到 0.64。它几乎每次都漏掉交互对（`c`、`d`）：模型族多数的影子规则看不到只有部分模型族能表示的效应（见[事后诊断](#看到结果后补充2026-10-20)）。相关副本 `e`/`f` 被选中的次数也少于单独的线性特征。
- **运行时间：FeatRanker 落后。** 每个配置的平均耗时，FeatRanker 为 3.2 到 19.4 s，其他为 0.3 到 4.8 s；单次运行的范围分别为 3.1 到 21.2 s 和 0.22 到 9.93 s。机器：10 核。分类的 `featranker_share_fast`（3.2 到 3.3 s）与 Boruta 的分类平均耗时（2.1 和 3.2 s）接近。
- **`max_shadow_q` 规则在这里没有帮助。** 它在每张表中的召回都不高于 `min_shadow_share=0.5`，两者噪声都为零，而耗时约为后者的两倍（10 次重采样而不是 5 次）。

## 方法

### 数据

合成数据，`n_rows = 1000`，10 个特征，每个随机种子从标准正态分布抽取。各特征扮演固定的角色，且每个随机种子下角色被分配到随机置换后的列上（因此没有方法能从列的位置获益）：

| 角色 | 定义 | 计为 |
|---|---|---|
| `a` | 线性：`2·a` | 信号 |
| `b` | 阈值：`3·[b > 0]` | 信号 |
| `c`、`d` | 交互：`2·c·d`（两者都没有边际效应） | 信号 |
| `e` | 线性：`1.5·e` | 信号 |
| `f` | `e + 0.1·noise`，`e` 的近似副本 | 中性 |
| 其余 4 个 | 纯噪声 | 噪声 |

回归：`y = 2a + 3·[b>0] + 2cd + 1.5e + sd·ε`，其中 `sd = 1`（standard）或 `2`（hard，特征和 ε 相同，噪声加倍）。分类：同一个潜在得分减去 1.5（使阈值项居中），再加上 `sd·ε`，经 logistic 链接后抽样为 0/1 标签。随机种子 0 到 4，因此每个表格单元是 5 次运行的平均值。

### 评分

每次运行中，对选择器保留的特征：`recall = |selected ∩ signal| / 5`，`noise selected = |selected ∩ noise|`（0 到 4），以及仅 fit/选择调用的墙钟时间。副本 `f` 是中性的：既不加分也不扣分，但“Copy kept”一列显示它被选中的频率。表中给出各随机种子上的均值 ± 样本标准差（n = 5）。

### 选择器与设置

所有选择器看到的都是同样的 1000 行，除非另有说明，均使用其文档记载的默认值。基准自带的随机森林使用 100 棵树；`random_state` 是选择器的划分和森林所用的随机种子。在 FeatRanker 内部它并不是一切的随机种子：其内置模型使用 `random_state=42`，随机种子驱动的是交叉验证划分、置换和影子。

| 选择器 | 设置 |
|---|---|
| `featranker_share_fast` / `_all` | `ConsensusSelector(min_shadow_share=0.5, cv=5, group="fast" or "all")`，评分器为 `r2`（回归）或 `roc_auc`（分类），`n_jobs=-1`；在整个样本上拟合，内部自行重采样 |
| `featranker_q_fast` / `_all` | `ConsensusSelector(max_shadow_q=0.05, cv=RepeatedKFold(5, 2), group="fast" or "all")`，评分器相同，`n_jobs=-1` |
| `boruta` | 在全部行上拟合不限深度的随机森林，使用 `BorutaPy`（其重要性是样本内的不纯度重要性），`perc=100`，`alpha=0.05`，`max_iter=100`；`n_estimators=100`，它覆盖了 BorutaPy 默认的 1000，对 Boruta 是一种不利条件；只选已确认的特征（待定的不选） |
| `permutation_rule` | scikit-learn 对随机森林在 70/30 划分上的 `permutation_importance`，重要性在那 30 % 上测量，使用森林的默认得分（回归用 `r2`，分类用准确率）和 `n_repeats=5`（scikit-learn 的默认值，重复次数少对这条规则是不利条件）；保留 `mean − 2·std > 0` 的特征 |
| `select_by_shuffling` | feature-engine 对随机森林的 `SelectByShuffling`，默认 `cv=3` 和默认阈值（平均性能漂移），评分器为 `r2` 或 `roc_auc` |

凡选择器支持的地方都使用 `n_jobs=-1`（FeatRanker，以及 Boruta、置换规则和 `SelectByShuffling` 内部的随机森林；`permutation_importance` 也是如此），因此耗时对应的是 10 核机器，不是单核数字。FeatRanker 的“all”组包含了可选的 xgboost 和 catboost 模型，因为两者都已安装。被剔除的配置：无；每个配置对每个随机种子都运行了。

值得了解的公平性选择：Boruta、置换规则和 `SelectByShuffling` 都未经调参运行，FeatRanker 的设置也一样；没有使用 FeatRanker 的 `feature_groups="auto"`（它会把 `e` 和它的副本归为一组，见下文），也没有对任何竞争方法做默认值之外的调参。评分器各不相同（FeatRanker 和 `SelectByShuffling` 使用 `r2` / `roc_auc`；置换规则使用森林的默认 `r2` / 准确率），因为每个工具都采用其文档记载的默认值或示例。`run.py` 现在在计时之前，为每个选择器和任务做一次不计时的预热调用；预先登记的运行早于此改动（见局限）。

## 环境

| 项目 | 值 |
|---|---|
| FeatRanker | 1.4.0，提交 `e486fbf`，导入自仓库的工作树 |
| Python | 3.12.7 |
| numpy / scipy / scikit-learn | 1.26.4 / 1.13.1 / 1.5.1 |
| pandas / joblib | 2.2.2 / 1.4.2 |
| xgboost / catboost | 3.1.3 / 1.2.8 |
| boruta / feature-engine | 0.4.3 / 1.9.4 |
| 机器 | macOS (arm64)，`os.cpu_count()` = 10 |
| 总运行时间 | 15.4 分钟 |

`boruta` 和 `feature-engine` 只装在一个用完即弃的虚拟环境里；它们不是 FeatRanker 的依赖，不在任何 extra 中，且 `benchmarks/` 被排除在 sdist 和 wheel 之外。

## 结果

5 个信号特征的召回、被选中的噪声特征数（共 4 个）、中性副本是否被保留，以及墙钟时间，均为 5 个随机种子上的均值 ± 标准差。

**回归，standard**

| 选择器 | Recall | Noise selected | Copy kept | Time (s) | Seeds |
|---|---|---|---|---|---|
| featranker_share_fast | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 6.2 ± 1.0 | 5 |
| featranker_share_all | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 10.3 ± 0.8 | 5 |
| featranker_q_fast | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 11.3 ± 0.2 | 5 |
| featranker_q_all | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 19.3 ± 0.8 | 5 |
| boruta | 1.00 ± 0.00 | 0.20 ± 0.45 | 1.00 ± 0.00 | 4.8 ± 4.6 | 5 |
| permutation_rule | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.4 ± 0.1 | 5 |
| select_by_shuffling | 0.44 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.7 ± 0.0 | 5 |

**回归，hard**

| 选择器 | Recall | Noise selected | Copy kept | Time (s) | Seeds |
|---|---|---|---|---|---|
| featranker_share_fast | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 5.9 ± 0.2 | 5 |
| featranker_share_all | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 9.9 ± 0.8 | 5 |
| featranker_q_fast | 0.88 ± 0.18 | 0.00 ± 0.00 | 1.00 ± 0.00 | 11.6 ± 0.3 | 5 |
| featranker_q_all | 0.92 ± 0.11 | 0.00 ± 0.00 | 1.00 ± 0.00 | 19.4 ± 1.1 | 5 |
| boruta | 1.00 ± 0.00 | 0.60 ± 0.55 | 1.00 ± 0.00 | 3.0 ± 3.1 | 5 |
| permutation_rule | 1.00 ± 0.00 | 0.20 ± 0.45 | 1.00 ± 0.00 | 0.4 ± 0.2 | 5 |
| select_by_shuffling | 0.44 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.7 ± 0.0 | 5 |

**分类，standard**

| 选择器 | Recall | Noise selected | Copy kept | Time (s) | Seeds |
|---|---|---|---|---|---|
| featranker_share_fast | 0.56 ± 0.09 | 0.00 ± 0.00 | 0.60 ± 0.55 | 3.2 ± 0.1 | 5 |
| featranker_share_all | 0.64 ± 0.09 | 0.00 ± 0.00 | 0.80 ± 0.45 | 9.4 ± 0.7 | 5 |
| featranker_q_fast | 0.48 ± 0.11 | 0.00 ± 0.00 | 0.20 ± 0.45 | 6.3 ± 0.2 | 5 |
| featranker_q_all | 0.52 ± 0.11 | 0.00 ± 0.00 | 0.40 ± 0.55 | 17.7 ± 0.5 | 5 |
| boruta | 1.00 ± 0.00 | 0.40 ± 0.55 | 1.00 ± 0.00 | 2.1 ± 1.4 | 5 |
| permutation_rule | 0.64 ± 0.09 | 0.80 ± 1.10 | 0.60 ± 0.55 | 0.3 ± 0.2 | 5 |
| select_by_shuffling | 0.40 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.7 ± 0.0 | 5 |

**分类，hard**

| 选择器 | Recall | Noise selected | Copy kept | Time (s) | Seeds |
|---|---|---|---|---|---|
| featranker_share_fast | 0.60 ± 0.00 | 0.00 ± 0.00 | 0.80 ± 0.45 | 3.3 ± 0.2 | 5 |
| featranker_share_all | 0.56 ± 0.09 | 0.00 ± 0.00 | 0.80 ± 0.45 | 9.3 ± 0.5 | 5 |
| featranker_q_fast | 0.44 ± 0.17 | 0.00 ± 0.00 | 0.20 ± 0.45 | 6.4 ± 0.2 | 5 |
| featranker_q_all | 0.52 ± 0.11 | 0.00 ± 0.00 | 0.40 ± 0.55 | 18.0 ± 0.5 | 5 |
| boruta | 1.00 ± 0.00 | 0.20 ± 0.45 | 1.00 ± 0.00 | 3.2 ± 2.7 | 5 |
| permutation_rule | 0.64 ± 0.26 | 0.00 ± 0.00 | 0.20 ± 0.45 | 0.3 ± 0.2 | 5 |
| select_by_shuffling | 0.48 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.7 ± 0.0 | 5 |

### 哪些角色被找到

每个角色在 5 个随机种子中被选中的比例。省略了噪声为 standard 的回归：除 `select_by_shuffling` 外，每个选择器在那里的每个随机种子中都找到了每个角色。

**回归，hard：每个角色被选中的随机种子比例**

| 选择器 | a (linear) | b (threshold) | c (interaction) | d (interaction) | e (linear) | f (copy of e) |
|---|---|---|---|---|---|---|
| featranker_share_fast | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| featranker_share_all | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| featranker_q_fast | 1.0 | 1.0 | 0.8 | 0.6 | 1.0 | 1.0 |
| featranker_q_all | 1.0 | 1.0 | 1.0 | 0.6 | 1.0 | 1.0 |
| boruta | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| permutation_rule | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| select_by_shuffling | 1.0 | 1.0 | 0.0 | 0.0 | 0.2 | 0.0 |

**分类，standard：每个角色被选中的随机种子比例**

| 选择器 | a (linear) | b (threshold) | c (interaction) | d (interaction) | e (linear) | f (copy of e) |
|---|---|---|---|---|---|---|
| featranker_share_fast | 1.0 | 1.0 | 0.0 | 0.0 | 0.8 | 0.6 |
| featranker_share_all | 1.0 | 1.0 | 0.2 | 0.0 | 1.0 | 0.8 |
| featranker_q_fast | 1.0 | 1.0 | 0.0 | 0.0 | 0.4 | 0.2 |
| featranker_q_all | 1.0 | 1.0 | 0.0 | 0.0 | 0.6 | 0.4 |
| boruta | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| permutation_rule | 1.0 | 1.0 | 0.2 | 0.4 | 0.6 | 0.6 |
| select_by_shuffling | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |

**分类，hard：每个角色被选中的随机种子比例**

| 选择器 | a (linear) | b (threshold) | c (interaction) | d (interaction) | e (linear) | f (copy of e) |
|---|---|---|---|---|---|---|
| featranker_share_fast | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.8 |
| featranker_share_all | 1.0 | 1.0 | 0.0 | 0.0 | 0.8 | 0.8 |
| featranker_q_fast | 1.0 | 0.8 | 0.0 | 0.0 | 0.4 | 0.2 |
| featranker_q_all | 1.0 | 1.0 | 0.0 | 0.0 | 0.6 | 0.4 |
| boruta | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| permutation_rule | 1.0 | 1.0 | 0.4 | 0.4 | 0.4 | 0.2 |
| select_by_shuffling | 1.0 | 1.0 | 0.2 | 0.0 | 0.2 | 0.0 |

## 解读结果

**FeatRanker 胜出之处。** 四种配置在两种任务、两种噪声水平下都没有误选。Boruta 在其 20 次运行中共选中 7 个噪声特征，置换规则选中 5 个（其中 4 个出现在 standard 分类中，那里它的召回也只有 0.64；1 个出现在 hard 回归中）。绝对差距很小，每次运行只差零点几个噪声特征。在回归中，使用 `min_shadow_share=0.5` 的 FeatRanker 与最佳召回持平（两种变体都是 1.00），且没有噪声。这是最清楚的胜出，尽管幅度不大：Boruta 在那里每次运行多选 0.2 到 0.6 个噪声特征，置换规则多选 0 到 0.2 个。FeatRanker 在回归中也每次都把副本 `f` 与 `e` 一起保留了下来。

**FeatRanker 落后之处。**

- *分类召回。* Boruta 在全部 10 次分类运行中都找到了所有五个信号（平均分别带有 0.4 和 0.2 个噪声特征）；FeatRanker 只找到 0.44 到 0.64。各角色表显示了原因：只有两者一起才起作用的 `c` 和 `d`，任何 FeatRanker 配置至多只在 5 个随机种子中的 1 个里选中它们，而 Boruta 总能找到。信号并不弱（见事后分析一节）。原因在于影子规则：`above_shadow_share` 是对模型族取平均的，而在分类的 `group="fast"` 中，7 个模型族里有 4 个（逻辑回归、线性间隔分类器、线性判别分析、朴素贝叶斯）是加性的，几乎从不把纯交互排在影子之上，因此 `c` 和 `d` 的平均值至多约为 3/7，低于 0.5 的截断值。事后诊断测量了这一点。回归的 `"fast"` 包含一个确实能给 `c` 和 `d` 打分的 RBF 核模型族，这就是回归能通过的原因。这是 FeatRanker 的一个局限：模型族多数规则对只有部分模型族能建模的效应是盲的。
- *`max_shadow_q`。* BH 校正规则在每张表中的召回都不高于较简单的 `min_shadow_share=0.5` 规则（例如 standard 分类使用 `group="all"` 时为 0.52 对 0.64，hard 回归中为 0.92 对 1.00），噪声同样为零，耗时约为两倍。在 5 个随机种子、1000 行的条件下，它在这里没有带来任何好处。
- *`group="all"` 与 `"fast"`。* 18 个或 22 个模型相对于 `"fast"` 的 5 个或 7 个，没有一致的增益；在 share 规则中，召回的差别在两个方向上至多为 0.08，而同一规则下每次运行的耗时约为 1.7 到 3 倍。在这份数据上 `"fast"` 已经足够。
- *运行时间。* 符合预期：FeatRanker 要在多次重采样中拟合许多模型。每个配置的平均耗时，FeatRanker 为 3.2 到 19.4 s，其他为 0.3 到 4.8 s；单次运行的范围分别为 3.1 到 21.2 s（FeatRanker）和 0.22 到 9.93 s（其他），因此 Boruta 最慢的运行与 FeatRanker 最快的运行有重叠，分类的 `featranker_share_fast`（3.2 到 3.3 s）与 Boruta 的平均值（2.1 和 3.2 s）接近。置换规则只拟合一个森林，`SelectByShuffling` 运行自己的 3 折交叉验证（它在每一折上重新拟合森林），而 Boruta 一旦做出判定就提前停止。
- *相关副本。* 在分类中，FeatRanker 在 0.4 到 1.0 的随机种子中保留了 `e`，在 0.2 到 0.8 中保留了副本 `f`，而单独的线性特征 `a` 在每个随机种子中都被找到。一个可能的原因（未经证实）：FeatRanker 用同一个共享的行顺序打乱影子块（`_with_shadows`），所以近乎共线的 `e`/`f` 对在影子之间仍保持共线。在评审期间对单个随机种子的检查中，线性判别分析给 `e` 和 `f` 的影子打出的 AUC 下降约为 0.056 和 0.055，而其他影子至多为 0.002，出现在某个随机种子的 5 个划分中的 3 个里（划分 0 到 2：0.056/0.055、0.061/0.035、0.034/0.034；划分 3 和 4 至多 0.008），这会抬高线性模型为这两个特征设定的门槛（`shadow_max`）。这只在一个随机种子上看到，尚未跨随机种子检验。置换重要性在近似重复的特征之间分摊功劳是另一个可能的原因，同样没有被单独分离出来。`feature_groups="auto"` 是针对后者的文档记载的补救办法，这里没有使用，因为基准采用默认值；它的效果没有被测量。Boruta 每次都同时保留了 `e` 和 `f`，按它的“全相关”定义这是正确的。

**其他选择器。** 使用默认阈值的 `SelectByShuffling` 只保留性能漂移至少达到平均漂移的特征，在这些运行中它丢掉了交互对，在大多数随机种子里还丢掉了 `e`（召回 0.40 到 0.48，没有噪声）。这是默认阈值的性质，未必是该方法的性质；较低的阈值可能会提高它的召回和噪声，这一点没有被检验。

## 局限

- **纯噪声上的影子规则。** 影子规则在纯噪声上的误选，以及它们在新随机种子下对已植入信号的召回，见[校准研究](calibration.md)；注意其中的回归零假设在很大程度上被哑基线（dummy baseline）过滤掉了。
- **合成数据。** 这些角色对恰好拟合它们的模型族有利；这组角色（线性、阈值、交互、相关副本）的选择就是为了把这种影响分散开，但换一个生成器可能会改变结果的排序。真实数据没有已知的真值（不知道哪些特征真正带有信号），这是使用合成数据的原因，也是它的局限。
- **只有一种规模。** 1000 行，10 个特征，5 个随机种子。在 5 个随机种子下，几个百分点的差异是噪声；请看标准差。更多的特征数和样本量可能会同时改变准确性和运行时间。
- **用默认值，不调参。** 没有任何选择器经过调参。调过 Boruta、阈值或 FeatRanker 的 `min_shadow_share` 的用户会得到不同的数字。
- **耗时**取决于机器和 `n_jobs=-1`；只应彼此比较，不要与其他硬件比较。Boruta 的耗时变化很大，因为它会提前停止。预先登记的运行没有预热，其第一次 FeatRanker 运行（`featranker_share_fast`，回归，standard，随机种子 0：7.9 s，而其他四个随机种子为 5.6 到 5.9 s）很可能包含了一次性的导入和工作进程启动开销，这抬高了该行的均值和标准差（6.2 ± 1.0 s）。该运行没有重做；带预热的事后运行把同一配置在 standard 回归上的耗时测为 5.6 到 6.0 s。
- **分类标签**是抽样得到的，所以即便真实模型也无法完美区分；评审期间，oracle 的 AUC 为 0.91 到 0.93，置换 `c·d` 使其下降 0.09 到 0.13，与 `b` 和 `e` 相当（评审者的测量，不在结果文件中）。因此漏掉交互并不是信号弱造成的假象。

## 看到结果后补充（2026-10-20）

**原因。** 预先登记的表显示 FeatRanker 在分类中漏掉了 `c·d` 交互。评审把原因追溯到按模型族平均的影子占比；本节检验这一解释。它是在已知预先登记的结果之后写的，因此是一项诊断，不属于主要比较，且上面预先登记的文件和表格没有任何改动（设计 D6）。

**运行了什么。** 再次运行 `featranker_share_fast`，这次记录每个角色、每个模型族的 `above_shadow_share`（对每个模型族，是其参与投票的成员中位于各自影子之上的比例，按划分计算，再对划分取平均），并增加一个配置 `featranker_share_tree`：规则相同（`min_shadow_share=0.5`，`cv=5`，评分器相同），但使用 `group="tree"`。随机种子、任务和变体相同，先做一次不计时的预热。文件：`benchmarks/results/20261020-posthoc.json`（4.2 分钟）。`featranker_share_fast` 的重新运行在全部 20 次运行中选中的特征与预先登记的运行完全相同。

**结果：tree 组找回了交互。**

**回归，standard**

| 选择器 | Recall | Noise selected | Copy kept | Time (s) | Seeds |
|---|---|---|---|---|---|
| featranker_share_fast | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 5.7 ± 0.1 | 5 |
| featranker_share_tree | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 8.5 ± 0.7 | 5 |

**回归，hard**

| 选择器 | Recall | Noise selected | Copy kept | Time (s) | Seeds |
|---|---|---|---|---|---|
| featranker_share_fast | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 5.9 ± 0.3 | 5 |
| featranker_share_tree | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 8.4 ± 0.9 | 5 |

**分类，standard**

| 选择器 | Recall | Noise selected | Copy kept | Time (s) | Seeds |
|---|---|---|---|---|---|
| featranker_share_fast | 0.56 ± 0.09 | 0.00 ± 0.00 | 0.60 ± 0.55 | 3.3 ± 0.2 | 5 |
| featranker_share_tree | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 8.0 ± 0.1 | 5 |

**分类，hard**

| 选择器 | Recall | Noise selected | Copy kept | Time (s) | Seeds |
|---|---|---|---|---|---|
| featranker_share_fast | 0.60 ± 0.00 | 0.00 ± 0.00 | 0.80 ± 0.45 | 3.2 ± 0.0 | 5 |
| featranker_share_tree | 0.92 ± 0.11 | 0.00 ± 0.00 | 1.00 ± 0.00 | 8.0 ± 0.6 | 5 |

**分类，standard：每个角色被选中的随机种子比例**

| 选择器 | a (linear) | b (threshold) | c (interaction) | d (interaction) | e (linear) | f (copy of e) |
|---|---|---|---|---|---|---|
| featranker_share_fast | 1.0 | 1.0 | 0.0 | 0.0 | 0.8 | 0.6 |
| featranker_share_tree | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

**分类，hard：每个角色被选中的随机种子比例**

| 选择器 | a (linear) | b (threshold) | c (interaction) | d (interaction) | e (linear) | f (copy of e) |
|---|---|---|---|---|---|---|
| featranker_share_fast | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.8 |
| featranker_share_tree | 1.0 | 1.0 | 1.0 | 0.8 | 0.8 | 1.0 |

在分类中，`group="tree"` 使召回从 0.56 提高到 1.00（standard），从 0.60 提高到 0.92（hard），且没有选中噪声，耗时约为 2.5 倍（8.0 s 对 3.3 s）。回归保持在 1.00。副本 `f` 也在更多随机种子中被保留（1.00 对 0.60 和 0.80），这与线性模型族是 `e`/`f` 问题的一部分相一致，但并不能证明这一点。

**`c` 和 `d` 按模型族的占比。** 5 个随机种子上每个模型族的“位于影子之上占比”的平均值（占比高于 0.5 意味着该模型族通常把该特征排在其影子之上）。最后一行是 0.5 规则所比较的那个数。

**分类，standard，featranker_share_fast：按模型族的位于影子之上占比，随机种子上的均值**

| 模型族 | c | d |
|---|---|---|
| bagging | 0.96 | 0.72 |
| boosting | 1.00 | 1.00 |
| discriminant | 0.04 | 0.00 |
| linear_margin | 0.08 | 0.00 |
| logistic | 0.08 | 0.00 |
| naive_bayes | 0.08 | 0.12 |
| single_tree | 0.64 | 0.40 |
| **规则所用的占比（对模型族取平均）** | 0.41 | 0.32 |

**分类，standard，featranker_share_tree：按模型族的位于影子之上占比，随机种子上的均值**

| 模型族 | c | d |
|---|---|---|
| bagging | 0.88 | 0.75 |
| boosting | 0.79 | 0.80 |
| single_tree | 0.64 | 0.40 |
| **规则所用的占比（对模型族取平均）** | 0.77 | 0.65 |

**分类，hard，featranker_share_fast：按模型族的位于影子之上占比，随机种子上的均值**

| 模型族 | c | d |
|---|---|---|
| bagging | 0.80 | 0.84 |
| boosting | 1.00 | 1.00 |
| discriminant | 0.04 | 0.00 |
| linear_margin | 0.04 | 0.00 |
| logistic | 0.12 | 0.04 |
| naive_bayes | 0.08 | 0.20 |
| single_tree | 0.12 | 0.20 |
| **规则所用的占比（对模型族取平均）** | 0.31 | 0.33 |

**回归，standard，featranker_share_fast：按模型族的位于影子之上占比，随机种子上的均值**

| 模型族 | c | d |
|---|---|---|
| bagging | 0.96 | 0.92 |
| boosting | 1.00 | 1.00 |
| kernel | 1.00 | 1.00 |
| linear | 0.12 | 0.00 |
| single_tree | 0.32 | 0.44 |
| **规则所用的占比（对模型族取平均）** | 0.68 | 0.67 |

**解读。** 在分类的 `"fast"` 中，boosting（1.00）和 bagging（0.72 到 0.96）能看到 `c` 和 `d`，单棵树部分能看到（standard 噪声下为 0.40 到 0.64），但四个加性模型族，即 logistic、linear margin、discriminant 和 naive Bayes，只有 0.00 到 0.20。对 7 个模型族取平均，占比是 0.41 和 0.32（standard）以及 0.31 和 0.33（hard），低于 0.5。在回归的 `"fast"` 中，RBF 核模型族给两者的得分都是 1.00，所以加上 boosting 和 bagging，五个模型族中有三个很强，占比为 0.68 和 0.67，高于 0.5。只用树模型族（`group="tree"`）没有加性投票者，占比升到 0.65 到 0.77（standard）和 0.55 到 0.57（hard）。`"all"` 组没有被插桩；二次判别分析会在那里抬高一个模型族（这会把占比限制在 0.5 左右）是评审者的解读，这里没有测量。

**这意味着什么。** 漏掉交互是 FeatRanker 组合各模型族方式的一个性质：影子占比是对模型族的平均，所以只有部分模型族能建模的效应（例如纯交互），需要多数模型族都能表示它。限制为树模型族可在这份数据上消除这个盲点，但这一选择是在看到结果之后做出的，会丢掉加性模型族本可贡献的部分，而且是在同样的五个随机种子上运行的，因此应把它当作诊断，而不是调优后的推荐。

## 复现

```bash
cd Featranker
python -m venv /tmp/bench
/tmp/bench/bin/pip install -e '.[all]' pytest \
    numpy==1.26.4 scipy==1.13.1 scikit-learn==1.5.1 pandas==2.2.2 joblib==1.4.2 \
    xgboost==3.1.3 catboost==1.2.8 boruta==0.4.3 feature-engine==1.9.4   # versions of the recorded run (Python 3.12.7)
PYTHONPATH=. /tmp/bench/bin/python benchmarks/run.py --seeds 0 --n-rows 300   # quick smoke run
PYTHONPATH=. /tmp/bench/bin/python benchmarks/run.py                           # full run, about 15 minutes
PYTHONPATH=. /tmp/bench/bin/python -m pytest benchmarks                         # tests (real-wrapper checks skip if boruta/feature-engine are missing)
/tmp/bench/bin/python benchmarks/run.py --render benchmarks/results/20261019.json   # print the tables of a saved run
# post-hoc diagnostic (see the last section):
PYTHONPATH=. /tmp/bench/bin/python benchmarks/run.py --selectors featranker_share_fast,featranker_share_tree --out benchmarks/results/20261020-posthoc.json
```

`.[all]` extra 会安装 `xgboost` 和 `catboost`，记录的运行中有这两个包；没有它们时，`group="all"` 运行的模型更少，数字也会不同。如果没有安装 `boruta` 或 `feature-engine`，对应的选择器会被记为缺失，运行继续；抛出异常的选择器会被记为错误。
