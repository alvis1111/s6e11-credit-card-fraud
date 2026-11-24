# TE logit50 固定融合候选

## 配方

根据 `review1.md` 中记录的既有候选配方，从 `experiments/2026-11-03_digit_te_bag/results/production_predictions.npz` 重新构建：

```text
sigmoid(0.5 × logit(current_stack) + 0.5 × logit(digit_te_bag))
```

不训练新模型，不搜索权重，不修改当前公共榜 0.94989 最佳。

## 复核结果

- 当前 Stacking 生产元层 OOF：**0.9497854186**。
- 数字键 TE 三种子袋化 OOF：**0.9505342700**。
- 固定 logit50 候选 OOF：**0.9507837643**，较当前 Stacking 提高 **+0.0009983456**。
- 与评审记录的 OOF 0.9507837643 相差约 **4.68×10⁻¹¹**，成功复现。
- 五个元折均改善，逐折增量为 **+0.0008584402、+0.0009527955、+0.0012877684、+0.0010005840、+0.0008726209**。

验证限制：这是探索性生产 OOF；固定融合配方已在评审流程中选择，不能将该分数称为独立留出确认。

## 文件

- 待提交候选：`results/submission_candidate_te_logit50.csv`，并归档到项目 `submissions/`。
- 指标：`results/candidate_metrics.json`。
- 预测：`results/predictions.npz`。
- 可复现脚本：`scripts/build_candidate.py`。

候选共 299,984 行，ID 顺序与唯一性、有限概率及 `[0,1]` 范围、结果与归档字节一致性均已校验。SHA-256：`bf559215c6f91e3945f1b932576f366ac74e0ce148ef7f0e5dde0de4e5351adf`。

该候选已由用户确认公共榜 **0.95128**（2026-11-04），较上一版 **0.94989** 提高 **+0.00139**。现已归档为 `submissions/submission_best_0.95128.csv` 并设为根目录 `submission.csv`；历史最佳文件均保留。
