# 小数位 depth-3 CatBoost 筛选

## 结论

不扩展五折、不生成候选。CatBoost 作为第七个 logit 特征加入当前小数位 Stacking 后，前两折合并 AUC 从 **0.947745532** 变为 **0.947765009**，仅提高 **+0.000019477**，低于预设的 +0.00005 继续投入门槛。当前公共榜 **0.94900** 最佳及根目录 `submission.csv` 保持不变。

## 配置

- 使用与 `2026-11-03_decimal_frequency` 相同的 60 列特征（原 24 列 + 36 个 CSV 小数位特征）。
- CatBoost：depth=3、learning_rate=0.03、l2_leaf_reg=3、最多 8,000 轮、早停 500、GPU。
- 嵌套外层 seed=314159，内层 seed=42；每个内层模型只用其训练部分拟合。
- 当前小数位 Stacking 的六个特征保持不变，新增 CatBoost 为第七个特征；元层仍为 `StandardScaler + LogisticRegression(C=1e-5)`。

## 结果

| 外层折 | CatBoost AUC | 当前小数位 Stacking | 加 CatBoost | 增量 |
|---|---:|---:|---:|---:|
| 0 | 0.942278656 | 0.943567032 | 0.943591536 | +0.000024504 |
| 1 | 0.950749554 | 0.951990786 | 0.952019589 | +0.000028804 |
| 合并 | 0.946487786 | 0.947745532 | 0.947765009 | +0.000019477 |

两折均用于筛选，不能视为独立确认。结果保存在 `results/decimal_cat_stacking_increment.json`，逐模型预测和参数保存在 `runs/`。

## 复现

```powershell
python experiments/2026-11-03_decimal_catboost/scripts/run_catboost.py --outer-folds 0 1 --max-models 8
python experiments/2026-11-03_decimal_catboost/scripts/evaluate_stacking.py --outer-folds 0 1
```
