# GPU TabM 低学习率受控复核（2026-11-02，未通过筛选）

状态：**未通过两折扩展门槛，停止该配置路线（README 为 2026-11-18 整理补写，数字取自本目录结果文件，未重跑）。**

## 目的

修正此前 TabM 试验中"CPU 训练"这一混杂因素：在 RTX 5060 上按同一架构（k=16、2 blocks、d_block=256、dropout 0.1、PiecewiseLinearEmbeddings vB / 48 bins / 16 维）复训第二套 CV 首折，只把学习率从 0.002 降到 0.0005，其余保持不变。

## 固定协议

- 外层：第二套 CV 第 0 折，`cv_seed=2026`，只跑这一折。
- 早停：按 TabM 自身验证 AUC，共 49 轮，最佳第 23 轮。
- 接入：与预计算的 Stacking OOF 做 10% / 20% 概率融合。
- 门槛：两折同向且合并 ≥ +5e-5 才扩展；本折单折即已为负，故不训练第二折。

## 结果（取自 `results/fold0_result.json`）

| 项 | 数值 |
|---|---:|
| TabM 单模型 AUC | 0.9469819799509627 |
| 同折 Stacking 基线 | 0.949275043698746 |
| 10% 融合 | 0.9490181022374794（**−2.5694e-4**） |
| 20% 融合 | 0.9487540361200485（**−5.2101e-4**） |
| 是否进入第二折 | 否 |

## 判定与限制

- 两个融合权重都为负，未达到 +5e-5 门槛 → 不扩展五折、不生成候选、不改 `submission.csv`。
- 这是对预计算 Stacking OOF 的**单折探索性对照**，不是完整嵌套验证；GPU 与学习率变化本身不代表必然提分。

## 产物

| 文件 | 内容 |
|---|---|
| `scripts/run_fold0.py` | 首折训练与融合评估 |
| `results/fold0_result.json`、`results/fold0_history.json` | 指标与逐轮曲线 |
| `runs/fold0_best.pt`、`runs/fold0_checkpoint.pt`、`runs/tabm_fold0.npz` | 权重、断点、预测 |
| `vendor/` | 当时解包的 torch 运行库（15,131 个文件 / 540 MB），**MANIFEST 排除**，不属于本轮实验产物 |
