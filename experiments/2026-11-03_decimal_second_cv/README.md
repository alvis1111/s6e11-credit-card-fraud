# 第二套 CV 小数位 LightGBM

## 结论

第二套 CV 的 LightGBM 扩展真实小数位特征后，五折嵌套 Stacking 从当前第一套小数位配方的 **0.948670690** 提高到 **0.948732969**，增量 **+0.000062279**，5/5 折改善。

候选 `submissions/submission_candidate_second_decimal_stacking_oof_0.949098.csv` 已由用户确认公共榜 **0.94916**，较上一版 **0.94900** 提高 **+0.00016**；现归档为 `submission_best_0.94916.csv` 并设为根目录 `submission.csv`。

## 方法

- 第一套 CV 的 LightGBM：保留 `2026-11-03_decimal_frequency` 的小数位版本。
- 第二套 CV 的 LightGBM：本轮改为相同的 36 个 CSV 真实小数位特征，原四叶、高分箱、学习率和早停配置不变。
- 第三套 CV、所有 XGBoost、所有 EBM 和元层 `C=1e-5` 均保持不变。
- 外层 seed=314159，第二套内层 seed=2026；外层标签不参与训练、早停或元层拟合。
- 第 0、1 外层折用于筛选，第 2–4 折为补齐复核。

## 结果

| 外层折 | 当前小数位 Stacking | 加第二套小数位 | 增量 |
|---|---:|---:|---:|
| 0 | 0.943567032 | 0.943650768 | +0.000083736 |
| 1 | 0.951990786 | 0.952049859 | +0.000059074 |
| 2 | 0.947440800 | 0.947514263 | +0.000073463 |
| 3 | 0.951432152 | 0.951481717 | +0.000049566 |
| 4 | 0.949049729 | 0.949095737 | +0.000046008 |
| 合并 | 0.948670690 | 0.948732969 | +0.000062279 |

生产版探索性元层 OOF 为 **0.949097641**，较当前 0.949031137 提高 **+0.000066504**。

## 文件与复现

- `runs/`：五折嵌套第二套小数位模型预测及参数。
- `production_runs/`：生产版 seed=2026 五折预测及参数。
- `results/second_decimal_stacking_increment.json`：五折嵌套增量。
- `results/candidate_metrics.json`：生产候选指标与校验。

```powershell
python experiments/2026-11-03_decimal_second_cv/scripts/run_second_decimal.py --outer-folds 0 1 2 3 4 --max-models 20
python experiments/2026-11-03_decimal_second_cv/scripts/evaluate_stacking.py --outer-folds 0 1 2 3 4
python experiments/2026-11-03_decimal_second_cv/scripts/train_production_second.py
python experiments/2026-11-03_decimal_second_cv/scripts/build_candidate.py
```

候选 SHA-256：`ea9e857d79fe40c1bf9de061a214a75ead524c24a6277019fb9fdcedabc14776`。
