# 第三套 CV 小数位 LightGBM

## 结论

第三套 CV 的 LightGBM 扩展真实小数位特征后，五折嵌套 Stacking 从前两套小数位配方的 **0.948732969** 提高到 **0.948777172**，增量 **+0.000044203**，5/5 折改善。收益小于前两套，但方向稳定。

已生成独立候选 `submissions/submission_candidate_third_decimal_stacking_oof_0.949144.csv`。公共榜未知，当前公共榜 **0.94916** 最佳及根目录 `submission.csv` 未改动。

## 方法

- 第一、二套 CV 的小数位 LightGBM 保留不变。
- 第三套 CV 的 LightGBM 使用相同 36 个 CSV 真实小数位特征，原四叶、高分箱、学习率和早停配置不变。
- 所有 XGBoost、EBM 和元层 `C=1e-5` 保持不变。
- 外层 seed=314159，第三套内层 seed=777。
- 第 0、1 折用于筛选，第 2–4 折为补齐复核。

## 结果

| 外层折 | 前两套小数位 Stacking | 三套全部小数位 | 增量 |
|---|---:|---:|---:|
| 0 | 0.943650768 | 0.943713342 | +0.000062574 |
| 1 | 0.952049859 | 0.952080791 | +0.000030932 |
| 2 | 0.947514263 | 0.947556996 | +0.000042733 |
| 3 | 0.951481717 | 0.951534919 | +0.000053201 |
| 4 | 0.949095737 | 0.949131197 | +0.000035459 |
| 合并 | 0.948732969 | 0.948777172 | +0.000044203 |

生产版探索性元层 OOF 为 **0.949143684**，较前两套配方的 0.949097641 提高 **+0.000046043**。

## 文件与复现

- `runs/`：五折嵌套第三套小数位模型预测及参数。
- `production_runs/`：生产版 seed=777 五折预测及参数。
- `results/third_decimal_stacking_increment.json`：五折嵌套增量。
- `results/candidate_metrics.json`：生产候选指标与校验。

```powershell
python experiments/2026-11-03_decimal_third_cv/scripts/run_third_decimal.py --outer-folds 0 1 2 3 4 --max-models 20
python experiments/2026-11-03_decimal_third_cv/scripts/evaluate_stacking.py --outer-folds 0 1 2 3 4
python experiments/2026-11-03_decimal_third_cv/scripts/train_production_third.py
python experiments/2026-11-03_decimal_third_cv/scripts/build_candidate.py
```

候选 SHA-256：`e4a64612ce4c0c23e7dd341a7755a7b095efd661ce5f26e27b8d84c13224308d`。
