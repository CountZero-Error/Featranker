# 校准研究

[English](../calibration.md) · 简体中文

[手册](README.md) | [快速入门](getting-started.md) | [参考](reference.md)

FeatRanker 1.5 把[影子命中检验](guide/noise-and-evidence.md#影子命中检验)标为未校准，而 1.6 增加了 `min_shadow_families` 和 `shadow_mode`，但没有测量它们。本研究在合成数据上、使用新的随机种子和运行前写定的决策规则，测量：每种影子规则选中纯噪声的频率，找到已植入信号的频率，以及独立的影子打乱对共线特征是否有影响。代码是 [`benchmarks/calibration.py`](https://github.com/CountZero-Error/Featranker/tree/main/benchmarks)（不属于软件包，CI 不运行）；数字来自 `benchmarks/results/20261020-calibration.json`。

> [!NOTE]
> 2026-11-20：本研究在 FeatRanker 1.22.0（内部构建；作为 2.0 的一部分首次发布）上重新生成（61.0 分钟），输出到 `benchmarks/results/20261120-calibration.json` 和 `.md`。唯一的变化是回归零假设的 `share` 一列：它降到了 0.000 到 0.005（1.6 记录中为 0.037 到 0.113），正是 1.8 的 `stability-denominator` 修复所预测的效果。决策 S 现在读作“independent recommended for collinear data: True”（`e` 召回的合并增益为 +0.030，保留副本的合并增益为 +0.045，没有变化；零假设占比被抬高到 0.05 以上的单元：0 个，原为 1 个）。`q` 和模型族各行以及分类各行没有变化。下面的文字和表格是 1.6 的记录（`20261020-calibration.json`），保持原样；凡是说本研究没有重新运行的地方，对 `share` 零假设各行以此说明为准。
>
> 2026-10-21：这里的 `share` 各行（`min_shadow_share`）是在重采样稳定性 `above_shadow_share` 只对有共识的划分取平均时算出的。FeatRanker 1.8 改为除以 `n_splits`（见[报告参考](report.md)），这消除了“观察”一节所述的单个幸运划分机制；`q` 和模型族各行不受影响。对回归零假设比率的影响已在 2026-11-20 测量（见上面的说明）。

## 2026-12-14 模型家族分歧研究

**在 30 次新运行中，双家族规则有 28 次同时保留了两个交互特征。** 总体占比规则同时保留两者的次数为 0。[预先登记的主检验](../../benchmarks/FAMILIES.md)采用二分类、乘积交互项、`fast` 和联合影子。按单列统计，双家族规则分别在 29 次运行中保留了各交互特征。在对应的纯噪声对照中，300 个组被选中的数量为 0，没有一次运行选中噪声组。在此设置下，两项指标均达到预设标准，即同时找回两个特征至少 27 次，纯噪声组入选率至多为 5%。

在 FeatRanker 2.1.0 上[复跑历史实验](../../benchmarks/results/families-20261214/replay.json)时，240 次运行中所有 5 种规则的选取结果均与存档一致。随后用种子 200 至 229 完成了[1,440 次新排序](../../benchmarks/results/families-20261214/synthetic.json)。下表每格按**总体占比规则 / 双家族规则**给出 30 次分类运行中同时保留两个目标特征的次数。对于这些设计的回归任务，两种规则每次都保留了这两个特征。

| 设计 | 快速模型联合影子 | 快速模型独立影子 | 树模型联合影子 | 树模型独立影子 |
|---|---:|---:|---:|---:|
| 乘积交互 | 0 / 28 | 0 / 29 | 25 / 29 | 27 / 29 |
| 噪声加倍 | 0 / 26 | 0 / 23 | 22 / 24 | 17 / 23 |
| XOR | 0 / 28 | 0 / 29 | 24 / 28 | 22 / 28 |
| 相关代理特征 | 0 / 27 | 1 / 25 | 26 / 25 | 24 / 22 |
| 加性对照 | 30 / 30 | 30 / 30 | 30 / 30 | 30 / 30 |

有相关代理特征时，双家族规则有时表现更差。在主检验中，把该规则支持的组加入总体占比规则所选的子集，累计找回了 58 个交互特征列，还额外选入了 3 个其他信号列和 2 个中性副本。在加性对照中，额外选入的组里还出现了一个噪声列。单凭家族分歧无法确认交互作用。

采用独立影子的快速分类模型在 2 次运行中通过双家族规则选中了 300 个纯噪声组中的 3 个。其余 7 种纯噪声配置均未选中任何组。全部 17 次没有共识的运行都按空选择计入。

最初生成提示时，每份报告的耗时中位数为 6.5 微秒。[2.2.0 版检查](../../benchmarks/results/families-20261214/verification-2.2.0.json)还会逐次核对各划分的投票。在 30 份保留的报告上，它复现了全部 63 个标记，无需拟合模型或调用预测。耗时中位数为 42.4 微秒，与排序耗时之比的中位数为 0.00018%，低于 10% 的上限。实际耗时取决于硬件和系统负载。

详见[各配置的计数、噪声入选情况及耗时](../../benchmarks/results/families-20261214/summary.json)、[复现步骤](../../benchmarks/results/families-20261214/README.md)和[真实数据比较](realdata.md)。[报告提示](report.md)列出值得在独立数据上验证的组，不会改变所选子集。

## 简要结论

- **命中检验（决策 Q）：允许。** 在本研究的零假设数据（特征与目标相互独立）上，8 个配置中没有任何一组的 `shadow_p_value <= 0.05`（每个配置 160 到 200 组中为 0 组；95% 上界为 1.8% 到 2.3%）。预先登记的规则允许给出这样的说法：“在本研究的零假设数据上，对内置的 `fast` 和 `tree` 模型，二项参考值是保守的”，但请结合下面的提醒来读：在 10 个划分下，该检验的实际水平是 0.0107（需要 10 个划分中至少 9 次命中），所以“保守”在一定程度上是内置的；而且在回归中，大多数零假设运行的投票划分太少，规则根本无法触发（事后观察，见“观察”）。分类才是有信息量的零假设。`calibrated` 仍为 `false`：自定义估计器、其他数据和相依的行都没有测试。
- **`min_shadow_families`（决策 F）：按规则算出的推荐是两种任务都取 N = 1。** N = 1 和 N = 2 几乎没有选中零假设的组（至多 1% 的零假设组，出现在分类中），并且在 `group="fast"` 下每个随机种子都找到了 `c·d` 交互；N = 3 在回归中通过（`c·d` 召回 0.90），但在分类中不通过（0.05 到 0.15）。该规则没有考虑信号研究中选中的噪声。事后看：在那里 N = 1 选中了一些噪声（每次运行 4 个噪声特征中至多 0.4 个），N = 2 至多 0.1 个，且 `c·d` 召回没有损失；在回归中，零假设无法区分 N = 1 与 N = 2。本研究并没有把 N = 2 单独列为它的推荐；见“观察”。
- **`shadow_mode`（决策 S）：不推荐。** 独立影子在 `e` 的召回（+0.03）和保留副本（+0.045）上给出了很小的合并增益，两者都在随机种子噪声之内，而规则的零假设保护只被一个单元触发（`share`，`tree`，回归：0.037 到 0.067），这个单元受下面所说的空共识效应影响。因此本研究对 `independent` 无论赞成还是反对都没有给出证据。默认值保持为 `"joint"`。重新生成的 1.22.0 运行把决策 S 算为 True（独立影子使 `e` 召回提高 +0.030，保留副本提高 +0.045，没有零假设单元高于 0.05）；这些增益在随机种子噪声之内，默认值仍为 `shadow_mode="joint"`。
- **`max_shadow_q=0.05` 从未选中零假设噪声，且在 10 个划分下功效很低**：召回 0.52 到 0.90，`c·d` 召回 0.00 到 0.75（分类 `fast`：0.00）。
- **`min_shadow_share=0.5` 在回归零假设中选中了噪声**（`fast` 模型：占零假设组的 7 到 11%，计入每次运行的每一组时为 7 到 9%；35 到 40% 的运行至少选中一个噪声组），但这在很大程度上是稳定性占比取平均方式造成的假象（见“观察”），而且在信号研究中 `share` 保留的噪声特征为 0.00，而 `fam1` 最多保留 0.4。它并不简单地是最宽松的规则。

## 方法

### 数据

- **零假设研究。** `n_rows = 1000`，10 个标准正态特征，目标与它们相互独立（回归：标准正态；分类：Bernoulli(0.5)）。随机种子 100 到 119（每个配置 20 次运行）。“零假设组”是这 10 个特征之一。
- **信号研究。** `benchmarks/run.py` 的生成器（线性的 `a`、阈值的 `b`、交互 `c·d`、线性的 `e`、`e` 的近似副本 `f`、四个噪声特征；见[基准测试](benchmark.md#数据)），standard 变体，`n_rows = 1000`。随机种子 100 到 109（每个配置 10 次运行）。全新的随机种子：基准测试用的是 0 到 4。

### 网格与规则

两种任务（`reg`、`clf`）；`group` 取 `fast`、`tree`；`shadow_mode` 取 `joint`、`independent`。对每个（研究、任务、group、mode、随机种子）组合生成一份 `FeatureRanker.rank_resampled()` 报告，使用 `RepeatedKFold(5, 2)`（10 个划分）、`n_repeats=10`、`random_state=seed`、`shadow_seed=seed`、评分器 `r2` 或 `roc_auc`、`n_jobs=-1`。每条规则都应用于那一份报告的稳定性表，所做的比较与 `ConsensusSelector` 相同，因此各规则是在完全相同的排名上比较的：

| 规则 | 在以下条件下保留一个组 |
|---|---|
| `share` | `above_shadow_share >= 0.5`（`min_shadow_share=0.5`） |
| `q` | `shadow_q_value <= 0.05`（`max_shadow_q=0.05`） |
| `fam1`、`fam2`、`fam3` | `shadow_families >= N`（`min_shadow_families=N`） |

### 指标

- **零假设：** `shadow_p_value <= 0.05` 的零假设组所占比例（精确的 Clopper-Pearson 95% 区间，它把一次运行中的各组当作独立试验；实际上并不完全独立，所以应把该区间视为近似）；对每条规则，给出被选中的零假设组所占比例，以及至少选中一组的运行所占比例。
- **信号：** 对每条规则，给出各随机种子上的平均值：5 个信号特征的召回、被选中的噪声特征数（0 到 4）、副本 `f` 是否被保留（中性）、交互对 `c`、`d` 的召回（每次运行为 0、0.5 或 1），以及 `e` 是否被选中。

### 决策，运行前写定

- **Q（命中检验）。** 对一个（任务、group、mode）配置：如果 `p <= 0.05` 的零假设组所占比例至多为 0.05，且其 95% 上界至多为 0.075，文档可以说“在本研究的零假设数据上，对内置的 `<group>` 模型，二项参考值是保守的”；否则报告测得的超出部分。无论哪种情况，`calibrated` 都保持为 `false`。
- **F（模型族规则）。** 对每种任务，取集合 {1, 2, 3} 中最小的 N，使其在该任务的每个零假设配置中，零假设组被选中的比例至多为 0.05，**并且**其在 `group="fast"` 下的信号研究 `c·d` 召回至少为 0.8。在冻结之前于代码中定下了设计文本留白之处：“每个配置”指全部四个 group 与 mode 的组合；“在 `group="fast"` 下”指两种影子模式，取较小的召回。
- **S（影子模式）。** 只有当 `independent` 在信号研究中，对任务、group 和规则合并后，`e` 的平均召回更高或保留副本的比率更高于 `joint`，并且没有任何（任务、group、规则）的零假设选中比例被它抬高到 0.05 以上（independent 高于 0.05 且高于 joint）时，才对共线数据推荐 `independent`。无论如何，默认值在 1.x 中都保持为 `"joint"`。在冻结之前于代码中定下了设计文本留白之处：比较是对任务、group 和规则合并进行的；“抬高”指 independent 高于 0.05 且高于 joint；任何为正的合并增益都算数（没有最小幅度）。

不从本研究的数字中得出其他任何结论；“观察”一节已按此标明。

## 冻结的设置

在完整运行之前固定。只有结果文件的 `calibration_sha256` 等于这个哈希时才算数；之后对 `benchmarks/calibration.py` 的任何改动都列在“偏差”之下，并重新运行整个研究。

| 项目 | 值 |
|---|---|
| `benchmarks/calibration.py` SHA-256 | `3ea044ade77e9cdaf696e493d9b50b3b9bf3becbf674aac81cf629025886bdd2` |
| 被测软件包 | FeatRanker 1.6.0，提交 `a1c7380`，从该提交的冻结副本运行 |
| 零假设研究 | 1000 行，10 个标准正态特征，目标独立（回归：标准正态；分类：Bernoulli(0.5)）；随机种子 100 到 119 |
| 信号研究 | `benchmarks/run.py` 生成器，standard 变体，随机种子 100 到 109 |
| 网格 | 任务 `reg`、`clf`；`group` 取 `fast`、`tree`；`shadow_mode` 取 `joint`、`independent` |
| 每份报告 | `rank_resampled`，`RepeatedKFold(5, 2, random_state=seed)`，`n_repeats=10`，`random_state=seed`，`shadow_seed=seed`，评分器 `r2` / `roc_auc`，`n_jobs=-1` |
| 规则 | `share`：`above_shadow_share >= 0.5`；`q`：`shadow_q_value <= 0.05`；`fam1`、`fam2`、`fam3`：`shadow_families >= N`；全部应用于同一份报告 |
| 决策规则 | 设计（D3）的 Q、F、S，由 `calibration.py` 计算 |

## 环境

| 项目 | 值 |
|---|---|
| FeatRanker | 1.6.0，提交 `a1c7380`，从该提交的冻结副本导入（软件包源码 SHA-256 `1068717ab3e74e2f4426d52bf5f2c6c7917c2094bbd8f1b26a90342c85f3cae0`），因此对工作树的并发修改不可能进入这次运行 |
| `benchmarks/run.py`（生成器） | 来自仓库；与 `a1c7380` 处的文件相同（SHA-256 `be1f53e84090940f619e6789eea240963d6fb23e76862aa6ab9ce4222dab97be`） |
| Python | 3.12.7 |
| numpy / scipy / scikit-learn / pandas | 1.26.4 / 1.13.1 / 1.5.1 / 2.2.2 |
| xgboost / catboost | 3.1.3 / 1.2.8（由 `tree` 组使用） |
| 机器 | macOS arm64，10 核，`n_jobs=-1` |
| 运行时间 | 240 份报告共 48.4 分钟（信号 15.9，零假设 32.4）；没有丢弃，没有错误 |

## 结果

**零假设研究：shadow_p_value 命中数与被选中的噪声组（占全部零假设组的比例 / 至少有一个的运行所占比例）**

| 任务 | Group | Mode | Runs | p <= 0.05 | 95% CI | share | q | fam1 | fam2 | fam3 |
|---|---|---|---|---|---|---|---|---|---|---|
| reg | fast | joint | 20 | 0.000 (0/160) | 0.000 to 0.023 | 0.113 / 0.35 | 0.000 / 0.00 | 0.000 / 0.00 | 0.000 / 0.00 | 0.000 / 0.00 |
| reg | fast | independent | 20 | 0.000 (0/200) | 0.000 to 0.018 | 0.070 / 0.40 | 0.000 / 0.00 | 0.000 / 0.00 | 0.000 / 0.00 | 0.000 / 0.00 |
| clf | fast | joint | 20 | 0.000 (0/200) | 0.000 to 0.018 | 0.010 / 0.10 | 0.000 / 0.00 | 0.010 / 0.05 | 0.010 / 0.05 | 0.010 / 0.05 |
| clf | fast | independent | 20 | 0.000 (0/200) | 0.000 to 0.018 | 0.010 / 0.10 | 0.000 / 0.00 | 0.010 / 0.10 | 0.005 / 0.05 | 0.005 / 0.05 |
| reg | tree | joint | 20 | 0.000 (0/160) | 0.000 to 0.023 | 0.037 / 0.20 | 0.000 / 0.00 | 0.000 / 0.00 | 0.000 / 0.00 | 0.000 / 0.00 |
| reg | tree | independent | 20 | 0.000 (0/180) | 0.000 to 0.020 | 0.067 / 0.35 | 0.000 / 0.00 | 0.000 / 0.00 | 0.000 / 0.00 | 0.000 / 0.00 |
| clf | tree | joint | 20 | 0.000 (0/200) | 0.000 to 0.018 | 0.000 / 0.00 | 0.000 / 0.00 | 0.000 / 0.00 | 0.000 / 0.00 | 0.000 / 0.00 |
| clf | tree | independent | 20 | 0.000 (0/200) | 0.000 to 0.018 | 0.000 / 0.00 | 0.000 / 0.00 | 0.005 / 0.05 | 0.000 / 0.00 | 0.000 / 0.00 |

**信号研究：随机种子上的均值**

| 任务 | Group | Mode | 规则 | Recall | Noise selected | Copy kept | c,d recall | e recall | Runs |
|---|---|---|---|---|---|---|---|---|---|
| reg | fast | joint | share | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| reg | fast | joint | q | 0.90 | 0.00 | 1.00 | 0.75 | 1.00 | 10 |
| reg | fast | joint | fam1 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| reg | fast | joint | fam2 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| reg | fast | joint | fam3 | 0.96 | 0.00 | 1.00 | 0.90 | 1.00 | 10 |
| reg | fast | independent | share | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| reg | fast | independent | q | 0.86 | 0.00 | 1.00 | 0.65 | 1.00 | 10 |
| reg | fast | independent | fam1 | 1.00 | 0.40 | 1.00 | 1.00 | 1.00 | 10 |
| reg | fast | independent | fam2 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| reg | fast | independent | fam3 | 0.98 | 0.00 | 1.00 | 0.95 | 1.00 | 10 |
| clf | fast | joint | share | 0.60 | 0.00 | 1.00 | 0.00 | 1.00 | 10 |
| clf | fast | joint | q | 0.52 | 0.00 | 0.40 | 0.00 | 0.60 | 10 |
| clf | fast | joint | fam1 | 1.00 | 0.20 | 1.00 | 1.00 | 1.00 | 10 |
| clf | fast | joint | fam2 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| clf | fast | joint | fam3 | 0.62 | 0.00 | 1.00 | 0.05 | 1.00 | 10 |
| clf | fast | independent | share | 0.66 | 0.00 | 1.00 | 0.15 | 1.00 | 10 |
| clf | fast | independent | q | 0.60 | 0.00 | 0.90 | 0.00 | 1.00 | 10 |
| clf | fast | independent | fam1 | 1.00 | 0.10 | 1.00 | 1.00 | 1.00 | 10 |
| clf | fast | independent | fam2 | 1.00 | 0.10 | 1.00 | 1.00 | 1.00 | 10 |
| clf | fast | independent | fam3 | 0.66 | 0.10 | 1.00 | 0.15 | 1.00 | 10 |
| reg | tree | joint | share | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| reg | tree | joint | q | 0.90 | 0.00 | 1.00 | 0.75 | 1.00 | 10 |
| reg | tree | joint | fam1 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| reg | tree | joint | fam2 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| reg | tree | joint | fam3 | 0.74 | 0.00 | 0.90 | 0.35 | 1.00 | 10 |
| reg | tree | independent | share | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| reg | tree | independent | q | 0.86 | 0.00 | 1.00 | 0.65 | 1.00 | 10 |
| reg | tree | independent | fam1 | 1.00 | 0.10 | 1.00 | 1.00 | 1.00 | 10 |
| reg | tree | independent | fam2 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| reg | tree | independent | fam3 | 0.70 | 0.00 | 1.00 | 0.25 | 1.00 | 10 |
| clf | tree | joint | share | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| clf | tree | joint | q | 0.64 | 0.00 | 0.70 | 0.10 | 1.00 | 10 |
| clf | tree | joint | fam1 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| clf | tree | joint | fam2 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| clf | tree | joint | fam3 | 0.56 | 0.00 | 0.70 | 0.05 | 0.70 | 10 |
| clf | tree | independent | share | 0.98 | 0.00 | 1.00 | 0.95 | 1.00 | 10 |
| clf | tree | independent | q | 0.68 | 0.00 | 0.70 | 0.20 | 1.00 | 10 |
| clf | tree | independent | fam1 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| clf | tree | independent | fam2 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 10 |
| clf | tree | independent | fam3 | 0.58 | 0.00 | 1.00 | 0.00 | 0.90 | 10 |

零假设表列出，对每条规则，被选中的零假设组所占比例，然后是至少选中一个零假设组的运行所占比例。“Runs”统计该配置的报告数；`p <= 0.05` 一列中的“groups”只统计有稳定性行的组（见局限：10 次回归运行没有稳定性行）。

### 脚本计算出的决策

**决策 Q（命中检验），按配置**

- `fast` models, reg, shadow_mode=joint: 0.0% (95% CI 0.0% to 2.3%, 0 of 160) -> ALLOWED: on this study's null data, the binomial reference values were conservative for built-in `fast` models
- `fast` models, reg, shadow_mode=independent: 0.0% (95% CI 0.0% to 1.8%, 0 of 200) -> ALLOWED: on this study's null data, the binomial reference values were conservative for built-in `fast` models
- `fast` models, clf, shadow_mode=joint: 0.0% (95% CI 0.0% to 1.8%, 0 of 200) -> ALLOWED: on this study's null data, the binomial reference values were conservative for built-in `fast` models
- `fast` models, clf, shadow_mode=independent: 0.0% (95% CI 0.0% to 1.8%, 0 of 200) -> ALLOWED: on this study's null data, the binomial reference values were conservative for built-in `fast` models
- `tree` models, reg, shadow_mode=joint: 0.0% (95% CI 0.0% to 2.3%, 0 of 160) -> ALLOWED: on this study's null data, the binomial reference values were conservative for built-in `tree` models
- `tree` models, reg, shadow_mode=independent: 0.0% (95% CI 0.0% to 2.0%, 0 of 180) -> ALLOWED: on this study's null data, the binomial reference values were conservative for built-in `tree` models
- `tree` models, clf, shadow_mode=joint: 0.0% (95% CI 0.0% to 1.8%, 0 of 200) -> ALLOWED: on this study's null data, the binomial reference values were conservative for built-in `tree` models
- `tree` models, clf, shadow_mode=independent: 0.0% (95% CI 0.0% to 1.8%, 0 of 200) -> ALLOWED: on this study's null data, the binomial reference values were conservative for built-in `tree` models

**决策 F（min_shadow_families），按任务**

- reg: recommended N = 1
  - N=1: worst null group-selection fraction 0.000, worst fast-group c,d recall 1.00, passes
  - N=2: worst null group-selection fraction 0.000, worst fast-group c,d recall 1.00, passes
  - N=3: worst null group-selection fraction 0.000, worst fast-group c,d recall 0.90, passes
- clf: recommended N = 1
  - N=1: worst null group-selection fraction 0.010, worst fast-group c,d recall 1.00, passes
  - N=2: worst null group-selection fraction 0.010, worst fast-group c,d recall 1.00, passes
  - N=3: worst null group-selection fraction 0.010, worst fast-group c,d recall 0.05, fails

**决策 S（shadow_mode）**

- independent recommended for collinear data: False (pooled gain in e recall +0.030, in copy kept +0.045; null fractions raised above 0.05: 1)
  - reg tree share: joint 0.037 -> independent 0.067

## 观察（不属于预先登记的决策）

下面的投票划分计数以及 `f8`/`f4` 的例子来自本研究的 Opus 评审中做的事后探查（在冻结副本上运行，不是预先登记的，也不在结果文件中）；p 值和其他每个数字都读自结果文件。

- **回归零假设主要测量的是哑基线门控。** 纯噪声让大多数模型停留在哑基线（dummy baseline）之下，因此几乎没有划分有共识。每个回归 `fast` 运行（随机种子 100 到 119）中 10 个划分里有共识的划分数，评审者的探查：`joint` [0,0,1,2,2,2,1,2,0,1,4,2,2,0,1,3,3,2,3,2]；`independent` [1,1,2,5,3,1,3,2,2,1,3,2,5,1,3,1,4,3,4,1]（中位数 2）。在结果文件中，80 次回归零假设运行里有 10 次（12.5%）（4 次 `fast` joint，4 次 `tree` joint，2 次 `tree` independent）在任何划分中都没有共识，所以报告没有稳定性表；这些运行什么都不选，也没有 p 值，这就是一些回归配置显示 160 或 180 个组而不是 200 个的原因。把缺失的组计入（每次运行 10 个）后，回归的 `share` 为 0.09 / 0.07（`fast` joint / independent）和 0.03 / 0.06（`tree`），其他每个单元不变或更低；没有决策改变。
- **对回归中的 Q 和计数规则的影响。** 在最多只有几个投票划分的情况下，`p <= 0.05`（10 次中至少 9 次命中）以及 `q` 和模型族规则，在大多数回归零假设运行中机械地不可能成立。结果文件中回归零假设最小的 p 值是 0.945（`fast` joint）、0.623（`fast` independent）、0.999（`tree` joint）和 0.989（`tree` independent），所以那里 0% 的命中只是薄弱的证据。**分类是信息量更大的零假设**：大多数划分都参与投票（评审者探查，每次运行的最少投票划分数：`fast` 为 10 个中的 4 到 10，中位数 9；`tree`，随机种子 100 到 105，为 8 到 10），最小的 p 值为 0.17（`fast`）和 0.62 到 0.95（`tree`）。Q 的“保守”结论也反映了该检验的设计：它在 10 个划分下的实际水平是 0.0107（至少 9 次命中，`p = 11/1024`），而且一个噪声特征必须击败 10 个影子中的最大值才算一次命中，所以它每个划分的命中概率远低于该检验所假设的 0.5。该检验在很大程度上是由构造决定而保守的，并不接近校准，而保守的检验功效也低：`q` 找回 `c·d` 的效果很差（见上面的信号表）。
- **为什么回归中 `share` 达到 11.3%。** 稳定性 `above_shadow_share` 只对有共识行的划分取平均，所以一个投票划分就可以给出 1.0 的占比。例子（`fast` joint，随机种子 102）：`f8` 和 `f4` 的占比为 1.0，只有一次命中，`shadow_p_value` 为 0.999。这是 1.6 软件包稳定性平均方式的性质，并不是 `share` 在真实信号上是更差规则的证据（在信号研究中它保留的噪声特征为 0.00）。FeatRanker 1.8.0 把稳定性占比改为对所有划分取平均（`stability-denominator`）；它已在 2026-11-20 重新运行（见顶部的说明）。
- **N = 1 与 N = 2。** 在信号研究中，`fam1` 在使用独立影子的 `fast` 回归中选中了噪声（每次运行 4 个噪声特征中有 0.40 个），在 `fast` 分类中也选中了（joint 0.20，independent 0.10），在使用独立影子的 `tree` 回归中也选中了（0.10）；`fam2` 在回归中一个也没选，在使用独立影子的 `fast` 分类中选中 0.10。在零假设数据上两者都选中 0 到 1%，回归零假设无法区分它们（见上文）。在本研究中 `fam2` 相对 `fam1` 没有损失 `c·d` 召回。算出的 N = 1 推荐是通过预先登记规则的最小 N；它忽略了信号研究中的噪声。实用建议（一种判断，不是研究结果）：更看重召回就用 N = 1，更看重误选就用 N = 2；在分类中对 `fast` 模型避免使用 N = 3。只有一种合成设计和 10 个随机种子；仍然只是一种启发式。
- **对计数规则来说，分类比 N = 1 和 2 更难**：`fam3` 需要三个模型族一致，在 0.00 到 0.15 的随机种子中找到了 `c·d`。
- **本研究并不能得出应当优先选择 `max_shadow_q` 或 `min_shadow_families` 而不是 `share` 的指导。** 在纯噪声上，`q` 和模型族规则几乎什么都没选（但见回归的提醒）；在信号研究中，`share` 保留 0.00 个噪声，而 `fam1` 每次运行最多保留 0.4 个，`q` 的召回则很低。

## 局限

- **合成数据、独立的行、只有一种规模。** 1000 行，10 个特征，高斯特征。分组或按时间排序的数据、更多特征以及其他样本量都未经测试；重叠的划分使区间只是近似的。
- **只有内置模型**（`fast` 和 `tree` 组）。自定义估计器不在涵盖范围内，这就是 `calibrated` 仍为 `false` 的原因。`linear` 和 `all` 组没有运行。
- **零假设的功效。** 零假设数据检验的是误选，而不是真实信号下的覆盖；信号研究有 10 个随机种子，所以它的均值以 0.1 为步长变动（一个特征的召回），几个百分点的差异是噪声。
- **纯噪声的回归目标被哑基线门控过滤了**，所以零假设对每条需要许多投票划分的规则（`p <= 0.05`、`q`、模型族规则）检验不足。分类零假设对它们的检验要充分得多，尽管并非每次运行都如此。
- **三个回归配置中的零假设组比计划的少**（空共识）；`frac_groups` 按设计排除了这些运行的组，上面的观察对此做了量化。
- **未记录。** `STABILITY_KEYS` 保留了 `above_shadow_share`、`shadow_p_value`、`shadow_q_value` 和 `shadow_families`，没有保留 `n_splits_ranked` 或 `shadow_hits`，所以每次运行的投票划分数只能通过重新运行软件包来重新推出。出错的运行不会被计入汇总；没有出现。如果某个配置的每次运行共识都为空，汇总也会失败（而不是悄悄地误报）；没有出现这种情况。
- **已在 1.8.0 中修复**（对所有划分取稳定性占比，`stability-denominator`）；这里的数字描述的是 1.6.0；2026-11-20 在 1.22.0 上的重新运行见顶部的说明。

## 偏差

无。记录上面的哈希之后，`benchmarks/calibration.py` 没有被改动；结果文件的 `calibration_sha256` 等于该哈希。冒烟运行（1 个随机种子，300 行）使用的是早期版本的 `calibration.py`（SHA-256 `5b7b2e1e394a...`，冻结的文件增加了一个单独的决策 Q 文本分支，用于只有上界不满足的情形，冒烟输出可以看到这一点；结果的计算方式相同）；冻结版本本身没有做过冒烟测试，但评审者用它重新运行了 240 份报告中的 4 份，得到了相同的稳定性表。冒烟结果不被使用。没有丢弃任何东西。

## 复现

```bash
# FeatRanker 1.6.0 from commit a1c7380 on PYTHONPATH (not the working tree), plus xgboost and catboost
PYTHONPATH=<copy of the a1c7380 package> python benchmarks/calibration.py
```

这会写出 `benchmarks/results/<date>-calibration.json`（使用 `--resume` 时，如果脚本哈希匹配，则继续已停止的运行）和一个包含上述表格的 `.md`。请检查结果中的 `calibration_sha256` 等于“冻结的设置”中的哈希。
