# 小数位三叶低学习率 LightGBM 筛选

## 结论

不扩展五折、不生成候选。三叶低学习率 LightGBM 替换当前小数位四叶模型后，两个外层折均下降，合并 Stacking AUC 从 **0.947745532** 降至 **0.947725329**，增量 **-0.000020202**。当前公共榜 **0.94900** 最佳及根目录 `submission.csv` 保持不变。

## 配置

- 与原小数位模型相同：24 个原始特征 + 36 个 CSV 真实小数位特征。
- 改动参数：`num_leaves=3`、`max_depth=2`、`learning_rate=0.015`、`min_child_samples=20`、早停 300；其余高分箱和采样参数保持。
- 嵌套外层 seed=314159、内层 seed=42，训练与预测方式与四叶对照一致。
- 只替换 Stacking 第一套 CV 的 LightGBM，其他五个特征和元层 `C=1e-5` 不变。

## 结果

| 外层折 | 三叶 LightGBM AUC | 当前小数位 Stacking | 三叶替换后 | 增量 |
|---|---:|---:|---:|---:|
| 0 | 0.943320339 | 0.943567032 | 0.943550156 | -0.000016876 |
| 1 | 0.951539026 | 0.951990786 | 0.951970424 | -0.000020361 |
| 合并 | 0.947391623 | 0.947745532 | 0.947725329 | -0.000020202 |

两折均用于筛选。逐模型预测及参数保存在 `runs/`，汇总位于 `results/decimal_lgb3_stacking_increment.json`。

## 复现

```powershell
python experiments/2026-11-03_decimal_lgb3/scripts/run_lgb3.py --outer-folds 0 1 --max-models 8
python experiments/2026-11-03_decimal_lgb3/scripts/evaluate_stacking.py --outer-folds 0 1
```
