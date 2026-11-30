# 用法

[English](../usage.md) · 简体中文

使用指南现在是由多个页面组成的手册。本页说明原来的每一节现在位于何处。

[手册](README.md) | [快速入门](getting-started.md) | [参考](reference.md)

## 从这里开始

| 你想要 | 前往 |
|---|---|
| 安装并为你的第一份数据排名 | [快速入门](getting-started.md) |
| 理解排名是如何确定的 | [概念](concepts.md) |
| 查找参数、方法或错误 | [参考](reference.md) |
| 从 shell 运行 | [命令行](cli.md) |
| 修复错误或警告 | [故障排查](troubleshooting.md) |

## 各主题的新位置

| 原来的章节 | 新位置 |
|---|---|
| API（`FeatureRanker`、`fit`、`rank_features`、`ablate`） | [参考](reference.md#featureranker) |
| 使用报告（`summary`、`to_frame`、`plot`） | [参考](reference.md#report)和[报告](report.md) |
| 选择任务、模型组和评分器 | [模型与评分](guide/models-and-scoring.md) |
| 多个指标 | [模型与评分](guide/models-and-scoring.md#多个指标) |
| 速度 | [性能](guide/performance.md) |
| 更少的评估行（`max_samples`） | [性能](guide/performance.md#更少的评估行max_samples) |
| 大数据 | [性能](guide/performance.md#大数据) |
| 你自己的模型 | [自定义模型](guide/custom-models.md#你自己的模型) |
| 按名称选择列 | [自定义模型](guide/custom-models.md#按名称选择列) |
| 并行模型 | [自定义模型](guide/custom-models.md#并行模型) |
| 缺失值 | [数据](guide/data.md#缺失值) |
| 类别特征 | [数据](guide/data.md#类别特征) |
| 样本权重 | [数据](guide/data.md#样本权重) |
| 标签与数据处理 | [数据](guide/data.md#标签与数据处理) |
| 命令行 | [命令行](cli.md) |
| 重采样排名 | [验证](guide/validation.md#重采样排名) |
| 时间序列与分组数据 | [验证](guide/validation.md#时间序列与分组数据) |
| 打乱存在依赖的行 | [验证](guide/validation.md#打乱存在依赖的行) |
| 影子特征 | [噪声与证据](guide/noise-and-evidence.md#影子特征) |
| 影子命中检验 | [噪声与证据](guide/noise-and-evidence.md#影子命中检验) |
| 模型族证据 | [噪声与证据](guide/noise-and-evidence.md#模型族证据) |
| 影子模式 | [噪声与证据](guide/noise-and-evidence.md#影子模式) |
| 证据与 SHAP | [噪声与证据](guide/noise-and-evidence.md#证据) |
| 管道中的特征选择 | [特征选择](guide/selection.md#管道中的-consensusselector) |
| 消融曲线 | [特征选择](guide/selection.md#消融曲线) |
| 汇总报告 | [特征选择](guide/selection.md#汇总报告) |
| 比较运行 | [特征选择](guide/selection.md#比较运行) |
| 分组置换与 `auto_groups()` | [特征选择](guide/selection.md#分组置换) |
| 故障排查 | [故障排查](troubleshooting.md) |

## 各指南

| 页面 | 内容 |
|---|---|
| [模型与评分](guide/models-and-scoring.md) | 任务、模型组、预设、评分器、多个指标 |
| [自定义模型](guide/custom-models.md) | 你自己的模型与管道、模型族、按名称选择列、`n_jobs` |
| [数据](guide/data.md) | 缺失值、类别特征、样本权重、标签 |
| [验证](guide/validation.md) | `rank_resampled()`、时间序列与分组数据、嵌套验证 |
| [噪声与证据](guide/noise-and-evidence.md) | 影子特征、命中检验、模型族证据、证据与 SHAP |
| [特征选择](guide/selection.md) | `ConsensusSelector`、消融曲线、`summarize()`、比较运行、`auto_groups()` |
| [性能](guide/performance.md) | 速度、`max_samples`、大数据、`max_categories` |
