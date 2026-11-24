# 残差 MLP 固定 10% 叠加筛选

日期：2026-11-06  
状态：w128 候选已由用户确认公共榜 **0.95186**，较上一版提高 **+0.00007**，已设为新最佳。

## 基线与协议

基线为用户确认的公共榜 **0.95179** 版本：TE logit50＋20% GPT-2，再固定加入 10% GLM-Boost。其生产 OOF AUC 为 **0.9516464821**，已有外层折合并 AUC 为 **0.9514623018**。

本轮不训练模型、不搜索权重，只复用上一轮已下载并校验的公开预测，固定比较：

`0.90 × rank01(GLM-Boost_blend) + 0.10 × rank01(residual_MLP)`

候选为 `gbn_bag5_w512`、`gbn_bag5_w128` 及两者等权池。通过条件为生产 OOF 和已有外层折两套结果的增量均至少 **+0.00005**，且均至少 **4/5 折改善**；通过者中只选择生产 OOF 增量最大的一组。

公开预测来源：<https://www.kaggle.com/datasets/goodpjw2008/s6e11-fraud-series-artifacts>。Kaggle CLI 于 2026-11-06 报告许可为 **CC0-1.0**。本轮输入数组 SHA-256 均与上一轮记录一致。

## 结果

| 成员 | 生产 OOF AUC | 生产增量 | 生产改善折 | 外层合并 AUC | 外层增量 | 外层改善折 | 结果 |
|---|---:|---:|---:|---:|---:|---:|---|
| w512 | 0.9517417995 | +0.0000953175 | 5/5 | 0.9515786971 | +0.0001163953 | 5/5 | 通过 |
| w128 | 0.9517463604 | +0.0000998784 | 5/5 | 0.9515835678 | +0.0001212660 | 5/5 | 通过，入选 |
| 两者等权池 | 0.9517443703 | +0.0000978882 | 5/5 | 0.9515812582 | +0.0001189564 | 5/5 | 通过 |

逐折结果、输入成员 AUC 和完整配置见 `results/metrics.json`；入选配方的 OOF、测试和外层预测见 `results/predictions.npz`。

## 候选

- 文件：`submissions/submission_candidate_residual_gbn_bag5_w128_rank10_oof_0.951746.csv`
- 行数：299,984
- SHA-256：`7910a4d172cf848077c7c08f8eca1bdc7d5d0cb5f64ae818483ea2ea158229ea`
- 预测范围：0.000005000266680889648 至 1.0
- 已核验：ID 顺序、ID 唯一性、sample submission 一致性、有限值、概率范围及结果／归档文件一致性。

该候选已由用户确认公共榜 **0.95186**，较公共榜 0.95179 提高 **+0.00007**。现已归档为 `submissions/submission_best_0.95186.csv` 并设为根目录 `submission.csv`，三者 SHA-256 均为 `7910a4d172cf848077c7c08f8eca1bdc7d5d0cb5f64ae818483ea2ea158229ea`；旧最佳 `submissions/submission_best_0.95179.csv` 保留。

## 复现

在项目根目录运行：

```bash
"C:/Users/GEM07/AppData/Local/Programs/Python/Python313/python.exe" "experiments/2026-11-06_residual_mlp10/scripts/evaluate.py"
```

复现脚本核验旧最佳归档 `submissions/submission_best_0.95179.csv` 的 SHA-256，因此当前根文件更新后仍可复现；它只重建候选，不覆盖根目录最佳文件。

## 验证边界

这是公开 OOF 与本地 OOF 的探索性固定权重融合，不是新的完全嵌套评估。已有外层折视图也复用了公开 OOF，不能视为对公开来源选择的独立确认；公共榜 **0.95186** 为用户提交后报告的显示分数。
