状态：8 个模型及配对评估已全部完成，未达到预注册门槛；不扩展五折、不生成候选，当前公共榜最佳 0.95424 保持不变。

# Scale-Aware 数字键 TE 两折筛选

## 目的

验证“整数长度 × 首位／前两位数字”能否在本地现有数字键 TE 成员及其最终 Stacking 上产生增量。该实验只检验本地当前配置，不声称这一机制为全球首创；Sameer 的公开实现已有类似长度×前导数字键。

公开假设来源为 Den Pugovkin 的 Scale-Aware Digit GLM notebook。其公开版本明确记录新候选尚未训练，父模型 OOF 0.950550250、公共榜 0.95123；这些不是本实验的结果。来源原文保存在 `experiments/2026-11-15_public_solution_search_round2/sources/s6e11-scale-aware-digit-glm/`。

## 固定设计

- 外层仅使用开发折 0、1；每折 4 个内层模型，共 8 次 LightGBM 拟合。
- 控制组为现有 120 列输入：60 个原始／小数位特征与 60 个 TE 特征。
- 候选仅追加 9 个 fold-safe TE 键，输入变为 129 列：
  - 六个数值列均增加“整数长度×首位”；
  - `amount_usd`、`account_balance_usd`、`merchant_risk_score` 另增加“整数长度×前两位”。
- 量化固定为 `cents=np.rint(100*x)`、`integer=cents//100`；零的整数长度记为 1，前导数字记为 0。
- TE 仍只在相应内层训练分区拟合，训练值采用五折交叉编码；inner/outer 验证映射只使用 inner-train 标签。
- 四叶 LightGBM、`max_bin=2047`、TE `smooth=20`、TE seed 0 及正则化 Stacking 全部冻结。
- 评估时逐位复现既有配对控制预测，并要求两折合并控制 AUC 等于 0.9484248557425498。

## 预注册晋级门槛

最终 Stacking 在两个外层折各自及两折合并的 AUC 增量均至少 **+0.00005**。不达标就停止，不补五折、不生成提交。两折属于重复使用的开发折，即使通过也只是筛选结果，不是独立最终验证。

## 复现

使用项目约定的 Python 3.13 环境，从项目根目录运行：

```powershell
python experiments/2026-11-15_scale_aware_digit_te/scripts/run_scale_aware.py --outer-folds 0 1
python experiments/2026-11-15_scale_aware_digit_te/scripts/evaluate.py --outer-folds 0 1
```

逐模型预测与配置保存在 `runs/`，评估结果保存在 `results/scale_aware_screening.json`。本筛选不生成候选 CSV。

## 实际结果

8 次训练全部完成，逐模型预测及参数均已保存。评估逐位复现了既有控制组的成员与 Stacking 预测，两折合并控制 AUC 为 0.9484248557425498，与参考值一致。

| 指标 | fold 0 | fold 1 | 两折合并 |
|---|---:|---:|---:|
| 控制组成员 AUC | 0.9451932188 | 0.9535730434 | 0.9493365819 |
| 候选成员 AUC | 0.9453537318 | 0.9536547094 | 0.9494520885 |
| 成员增量 | +0.0001605130 | +0.0000816661 | +0.0001155066 |
| 控制组 Stacking AUC | 0.9442601624 | 0.9526681264 | 0.9484248557 |
| 候选 Stacking AUC | 0.9442811042 | 0.9526891869 | 0.9484468903 |
| **Stacking 增量** | **+0.0000209419** | **+0.0000210605** | **+0.0000220346** |

候选成员自身在两折均有改善，但最终 Stacking 增量均低于 +0.00005，0/2 折达到门槛，因此未通过。按预注册规则停止该本地配置：不补齐五折、不生成候选、不调整权重继续扫参。此结果只关闭当前九键、单 TE 种子和现有四叶 LightGBM 组合，不证明所有 scale-aware 表示在其他模型中均无效。

当前公共榜最佳 **0.95424** 与根目录 `submission.csv` 不变。
