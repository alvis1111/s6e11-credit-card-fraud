# CSV 小数位／频次特征消融

## 结论

- **小数位特征通过**：五折嵌套 Stacking 从 0.948603847 提高到 **0.948670690**，增量 **+0.000066843**，5/5 折改善。
- **频次特征未通过**：前两折分别 -0.000108452、-0.000412093，未训练组合特征。
- 候选 `submissions/submission_candidate_decimal_stacking_oof_0.949031.csv` 已由用户确认公共榜 **0.94900**，较上一版提高 **+0.00015**；现归档为 `submission_best_0.94900.csv` 并设为根目录 `submission.csv`。

## 方法

六个数值列来自 `amount_usd`、`hours_since_last_txn`、`distance_from_home_km`、`account_balance_usd`、`velocity_score`、`merchant_risk_score`。小数位特征直接读取 CSV 文本，避免二进制浮点提位误差；每列增加整数部分、小数部分、两个十进制数字、小数长度和整值标志，共 36 列。

嵌套复核只替换 `2026-11-02_nested_stacking` 中 seed=42 的 LightGBM，其余 XGBoost、EBM、三套 CV、外层／内层划分和元层 `C=1e-5` 均保持不变。每个候选模型仅用内层训练部分拟合，外层标签不参与训练或早停。第 0、1 外层折用于筛选，第 2–4 折为后续补齐复核。

## 主要结果

| 验证 | 对照 AUC | 候选 AUC | 增量 | 逐折 |
|---|---:|---:|---:|---|
| 五折小数位 LightGBM | 0.948168975 | 0.948372721 | +0.000203746 | 5/5 改善 |
| 五折嵌套 Stacking | 0.948603847 | 0.948670690 | +0.000066843 | 5/5 改善 |
| 生产版探索性元层 OOF | 0.948941375 | 0.949031137 | +0.000089762 | 5/5 改善 |

## 文件

- `runs/`：嵌套消融的逐模型预测与参数。
- `production_runs/`：生产版五折小数位 LightGBM 预测与参数。
- `results/ablation_metrics.json`：前两折小数位／频次筛选。
- `results/decimal_ablation_5fold.json`：五折小数位 LightGBM 对照。
- `results/decimal_stacking_increment.json`：五折嵌套 Stacking 增量。
- `results/candidate_metrics.json`：生产候选指标与文件校验。
- `results/production_predictions.npz`：生产版 OOF 和测试预测。

## 复现

从项目根目录运行：

```powershell
python experiments/2026-11-03_decimal_frequency/scripts/run_ablation.py --outer-folds 0 1 2 3 4 --variants decimal --max-models 20
python experiments/2026-11-03_decimal_frequency/scripts/evaluate.py --outer-folds 0 1 2 3 4 --variants decimal --output decimal_ablation_5fold.json
python experiments/2026-11-03_decimal_frequency/scripts/evaluate_stacking.py --outer-folds 0 1 2 3 4 --variant decimal
python experiments/2026-11-03_decimal_frequency/scripts/train_production_decimal.py
python experiments/2026-11-03_decimal_frequency/scripts/build_candidate.py
```

脚本会跳过已有结果。候选 SHA-256：`8abef9a215b36ebdf243ce7edcd93549a77f79696cce5df4aaf48d7f41b86ece`。
