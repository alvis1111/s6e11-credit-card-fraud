# 公开 GPT-2 target-first 预测融合

## 数据来源与许可

- 数据：`https://www.kaggle.com/datasets/masayakawamata/s6e11-gpt2-target-first-oof`
- 方法：GPT-2 target-first classifier，五折、10 种特征顺序。
- 许可：CC BY 4.0。复用时署名 Masaya Kawamata，并保留源数据 README 中的方法 credits。
- 本轮只复用公开预测，没有训练 GPT-2。

## 完整性核验

- 本地 `train.csv`／`test.csv` SHA-256 与 manifest 完全一致，确认行顺序依据。
- `oof.npy`、`test.npy`、`fold_ids.npy` 的 SHA-256 均与 manifest 一致。
- 数组形状分别为 699,960、299,984、699,960，全部有限。
- `fold_ids.npy` 与 `StratifiedKFold(5, shuffle=True, random_state=42)` 逐行一致。
- 本地重算 pooled OOF AUC 为 **0.9500272037932737**，与作者记录一致；五个公开折的 AUC 也逐项一致。
- 输出按 **log-odds** 使用，没有重复取 logit。

## 固定融合协议

基线为当前公共榜 0.95128 的 TE logit50：

```text
expit((1-w) × logit(TE_logit50) + w × GPT2_log_odds)
```

只测试 w=0.05／0.10／0.20。预设通过条件：整体 OOF 增量至少 +0.00005，且至少 4/5 个当前生产元折改善；通过者中只选择整体 OOF 最强的一档生成一个候选。

## 结果

| GPT-2 权重 | 融合 OOF | 相对 TE logit50 | 改善元折 |
|---:|---:|---:|---:|
| 5% | 0.9510337528 | +0.0002499886 | 5/5 |
| 10% | 0.9512301289 | +0.0004463647 | 5/5 |
| 20% | **0.9514866205** | **+0.0007028563** | **5/5** |

20% 候选的逐折增量为 **+0.0009734108、+0.0005397672、+0.0005015395、+0.0006579240、+0.0008395015**。

验证限制：公开 GPT-2 OOF 与本地生产 OOF 来自不同的基模型 CV 工作流程。融合分数属于探索性证据，不是新的完全嵌套验证；权重选择和评分使用同一份 OOF。

## 候选

`results/submission_candidate_gpt2_logit20_oof_0.951487.csv`，同步归档到项目 `submissions/`。

候选共 299,984 行，ID 顺序与唯一性、有限概率及 `[0,1]` 范围、结果与归档字节一致性均已校验。SHA-256：`a31626efeed36ee483a74f2fc6a415648cb47dd680e490132e2a28707f213a4f`。

完整指标与三档预测分别位于 `results/blend_metrics.json` 和 `results/predictions.npz`，复现脚本为 `scripts/evaluate_blend.py`。

该候选已由用户确认公共榜 **0.95166**（2026-11-04），较上一版 **0.95128** 提高 **+0.00038**。现已归档为 `submissions/submission_best_0.95166.csv` 并设为根目录 `submission.csv`；历史最佳文件均保留。
