# API

[English](../api.md) · 简体中文

[手册](README.md) | [快速入门](getting-started.md) | [参考](reference.md)

## 公开 API

从 1.0 起，以下内容是 FeatRanker 的公开 API：

| 类别 | 公开内容 |
|---|---|
| Python 名称 | `featranker.__all__` 中的所有内容：`FeatureRanker`、`ConsensusSelector`、`Report`、`auto_groups`、`summarize`。还有 `featranker.__version__`。 |
| 参数与方法 | 这些名称已记录的参数、方法和拟合后的属性（见[参考](reference.md)）。 |
| 报告 | [报告](report.md)中记录的报告键及其含义。 |
| 命令行 | `featranker` 命令及其参数（`featranker --help`）。 |

其余一切都是内部实现，在任何版本中都可能变化：`featranker` 本身以外的模块、任何以 `_` 开头的名称、内置模型注册文件的布局、进度条文字，以及警告、错误和 `summarize()` 消息的确切措辞（发现代码是公开的；消息不是）。

<a id="report-schema"></a>

## 报告模式

每个报告都由 `featranker/report.schema.json` 描述（JSON Schema draft 2020-12，随包提供）。它是宽松的：只规定核心键和类型，允许未知的键。每个模型条目可以带有 `param_hashes`（字符串）；`ablate()` 会比较它。稳定性承诺涵盖由 2.x 用 2.x 的输入生成的报告。每个报告都带有 `schema_version`（所有 2.x 报告均为整数 `2`；模式要求它存在），由生成报告的代码写入，与 `provenance` 无关。当报告的 `schema_version` 不是 2 时（较旧的 1.x 报告没有它），`ablate()` 会发出警告（`UserWarning`），其输出可能无法通过模式验证。对带有类别列的内置模型 1.x 报告，会使用 1.x 所用的稠密独热编码预处理来做消融。随机种子必须在 0..2**64 - 1 之内，而 `n_repeats`、`top_k`、`k`、`max_samples` 和 `max_train_samples` 必须小于 2**63；两者都在任何分组或拟合之前检查。

```text
import json
from importlib.resources import files
from jsonschema import Draft202012Validator  # pip install jsonschema

schema = json.loads((files("featranker") / "report.schema.json").read_text(encoding="utf-8"))
Draft202012Validator(schema).validate(json.loads(json.dumps(report)))
```

2.x 的承诺：每个报告都能通过随包提供的模式验证；次版本只增加可选键；删除、重命名必需键或更改其类型需要主版本。

## 稳定性政策

FeatRanker 从 1.0.0 起遵循[语义化版本](https://semver.org)：

- **主版本**（2.0）：可以删除或更改公开行为。
- **次版本**（1.x）：增加功能。报告可能获得新的键；读取报告的代码应忽略它不认识的键。可能增加内置模型及其模型族，这可能改变排名；变更会列在发布说明中。
- **补丁版本**（1.x.y）：只做修复。

在公开内容被删除之前，它会先以 `DeprecationWarning` 弃用至少一个次版本；脚本或命令行的最终用户默认应当看到的弃用则改用 `FutureWarning`。在同一版本内，给定[并行模型](guide/custom-models.md#并行模型)中描述的随机种子，结果是可复现的；当估计器或注册表变化时，不同版本之间可能有差异。

## 弃用

目前没有。

## 已移除

| 弃用于 | 移除于 | 名称 | 说明 |
|---|---|---|---|
| 1.1 | 2.0 | `to_prompt()`、`explain()` 和 `featranker.interpret` 模块 | 在 2.0 中移除，即上述政策下的主版本。报告的[证据](guide/noise-and-evidence.md#证据)取代了让 LLM 阅读的需要。 |

## 类型标注

包随附 `py.typed` 标记，因此 mypy 和 Pyright 等类型检查器会读取 FeatRanker 的注解。`rank_features()`、`rank_resampled()` 和 `ablate()` 的注解返回 `Report`，所以它的辅助方法可以通过类型检查。CI 在每次推送时，对该包以及一个使用公开 API 的小型消费者文件运行 mypy。

## 发布

当版本标签被推送时，发布由 `.github/workflows/release.yml` 完成。它的 actions 固定到完整的提交 SHA（版本写在注释中）；只有在升级到经过审查的上游发布版本时才更新固定值。它会运行测试和 mypy，检查标签等于 `v` 加上 `pyproject.toml` 中的版本，构建并检查包，在检出目录之外的全新虚拟环境中安装构建出的 wheel 并在其上运行 `tests/smoke_installed.py`（先只装核心，再装 `[all,shap,plot]`），并通过 PyPI 的[可信发布](https://docs.pypi.org/trusted-publishers/)上传，因此任何地方都不存储 API 令牌。

一次性设置：

1. 在 pypi.org 上，打开 `featranker` 项目 → **Publishing** → 添加一个 GitHub 发布者，所有者为 `CountZero-Error`，仓库为 `Featranker`，工作流为 `release.yml`，环境为 `pypi`。
2. 在 GitHub 上，于 **Settings → Environments** 下创建环境 `pypi`（可选：要求审批人，这样每次上传都要等待批准）。

`tests.yml` 中的 `wheel` 任务在每次推送时运行同样的冒烟测试（Python 3.10 配最旧的受支持 scikit-learn，Python 3.13 配最新的）。手动运行的方法：构建 wheel，把它安装到全新的虚拟环境中，并在位于检出目录之外的虚拟环境里运行 `python tests/smoke_installed.py --expect-version X.Y.Z [--extras]`（工作目录无关紧要）；`X.Y.Z` 是 `pyproject.toml` 中的版本，已安装的元数据必须与之一致。它拒绝针对源码树运行，且不带 `--extras` 时要求环境只含核心。

每次发布：提升 `pyproject.toml` 中的 `version`，更新变更日志，提交，然后执行 `git tag vX.Y.Z && git push origin vX.Y.Z`。
