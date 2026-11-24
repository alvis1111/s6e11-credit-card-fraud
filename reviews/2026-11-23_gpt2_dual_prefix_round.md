# 2026-11-23 自训 GPT-2 双前缀训练目标 · fold 0

**结论：关闭。** 折 0 单独比同预算 CE 对照好 +3.59e-5，接入 0.95393 主选后 **−8.320e-5**，未过 +5e-5 门槛；残差单独 AUC 0.4919（反向），任何 α 都为负。

| 项 | 对照 CE | 处理 双前缀差 BCE |
|---|---|---|
| 折 0 AUC | 0.948054719 | 0.948090654 |
| 训练 | 57.6 min | 285.5 min |
| 主口径 Δ | — | **−8.320e-5** |
| 次口径 Δ | — | −8.266e-5 |

诊断：ρ(t,c)=0.9775、ρ(t,main)=0.9686；残差均值 欺诈 −0.001655 / 正常 +0.000028；α 0.02/0.05/0.10/0.20/0.35 → −1.16e-5 / −3.42e-5 / −8.32e-5 / −2.26e-4 / −5.56e-4。

## 为什么停

- 预注册要求两折均优于对照且接入主选每折 ≥ +5e-5；折 0 主口径为负 8.3e-5，fold 1 无意义。
- 处理与对照几乎同一模型（ρ 0.977），说明双前缀差目标在这套 12 层编码器上没有学出新的区分信息；差异集中在反方向。
- 成本是 5 倍训练时间，收益为负。

## 归档

`experiments/2026-11-23_gpt2_dual_prefix_2fold/`：README（预注册、执行记录、fold 0 结果与诊断）、`scripts/{lm_nat,lm_dual,evaluate_blend,diagnose_blend}.py`、`results/{control_oof_0,treatment_oof_0}.npy`、`results/{summary,blend_eval,diagnostic}.json`、`runs/fold0_full_paused.log`、`kernel_fold{0,1}/`。

主选不变：`final_selection/submission_cv_0.95393.csv`（ref 58705235，OOF 0.9527723622）。本轮未生成候选、未提交。
