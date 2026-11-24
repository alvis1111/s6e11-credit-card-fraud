# Alex 预测库去重与固定 10% 筛选

日期：2026-11-11  
状态：三个未入 Part 12 的成员全部未通过，不生成候选；当前公共榜 **0.95285** 最佳保持不变。

## 来源与去重

来源：[alexchilton / S6E11 OOF + test predictions](https://www.kaggle.com/datasets/alexchilton/s6e11-oof-predictions)，许可为 **CC0-1.0**。当前 `oof_manifest.json` 共 38 个成员；Part 12 含 36 个 Alex 来源条目，二者真正交集为 **35** 个指纹。Part 12 另保留一个当前 manifest 已移除的旧指纹 `015ea1ed1f5bd220`。

按指纹精确比较后，仅有以下 3 个成员未进入 Part 12：

- `336839113ad09b30`：调优 CatBoost，特征工程输入。
- `989e37e5bd1f1063`：kNN rate，特征工程输入。
- `spline_glm_88df84742d`：Spline GLM，设计矩阵输入。

下载并核验三对 OOF／test 数组，行数分别为 699,960／299,984，数值有限且位于 `[0,1]`，本地 AUC 与 manifest 的四舍五入记录一致。输入哈希、逐折覆盖和完整结果见 `results/metrics.json`，成员去重明细见 `results/dedup.json`。

Spline GLM 与 Part 12 已有的 `goodpjw2008:glm_sb` 不是逐值完全相同，但 Spearman 相关为 **0.9999988047**，几乎完全同序，不能视为强独立信息。

## 对照协议

基线为用户确认的公共榜 **0.95285**：Part 12 wide_lm_stack 单独预测，OOF AUC **0.9525651344**。每个成员只测试固定公式：

`expit(0.90 × rank_logit(Part12) + 0.10 × rank_logit(Alex_member))`

其中 `rank_logit(x) = logit(rankdata(x)/(n+1))`。不搜索权重、不做成员池、不训练模型。通过条件仍为两套视图整体增量均至少 +0.00005，且至少 4/5 折改善。

## 结果

| 成员 | 单模 OOF AUC | 与 Part 12 Spearman | 融合 OOF AUC | 增量 | 改善折数 | 结果 |
|---|---:|---:|---:|---:|---:|---|
| 调优 CatBoost | 0.9474953436 | 0.9554968472 | 0.9525103163 | -0.0000548182 | 0/5 | 未通过 |
| kNN rate | 0.8993045576 | 0.5791945733 | 0.9520392277 | -0.0005259068 | 0/5 | 未通过 |
| Spline GLM | 0.9458622444 | 0.9525529747 | 0.9525021652 | -0.0000629692 | 1/5 | 未通过 |

三个成员均为整体下降，未达到扩展门槛，因此没有生成提交文件，也不继续调整权重。低相关的 kNN 反而下降最多，再次说明低相关本身不等于融合收益。

## 复现与限制

先运行成员去重，再运行筛选：

```bash
"C:/Users/GEM07/AppData/Local/Programs/Python/Python313/python.exe" "experiments/2026-11-11_alex_residual_pool/scripts/deduplicate.py"
"C:/Users/GEM07/AppData/Local/Programs/Python/Python313/python.exe" "experiments/2026-11-11_alex_residual_pool/scripts/evaluate.py"
```

本轮是公开 OOF 的探索性固定权重融合，不是新的完全嵌套评估。Part 12 的生产和已有外层视图在这轮使用相同公开预测，不能当作独立确认。根目录 `submission.csv` 未修改，仍为公共榜 **0.95285** 最佳。
