# megayak target-first LM 更新核查（2026-11-20，固定权重未通过）

状态：**数据集在 2026-11-19 00:45 被替换；新 `lm_oof.npy` 是完整的五折（README 写明 folds [0,1,2,3,4]），OOF AUC 0.950428。固定 10% 接到主选：−2.29e-5，2/5 折，不可直接采用。** 它是 P2 重拟合的候选材料，不是固定融合的候选。

## 来源与校验

`megayak/s6e11-target-first-lm`，2026-11-19 00:45 更新（`lm_oof.npy`、`lm_test.npy`、`lm_member.py` 全部被替换，新增 `lm_test_fold0.npy`）。README：GPT-2 small，作者自训，未用公开预测，fold = `StratifiedKFold(5, shuffle=True, random_state=42)`，699,960 行，无 NaN。

| 项 | 数值 |
|---|---:|
| LM OOF AUC | 0.950428 |
| 主选 OOF AUC | 0.952718 |
| 与主选 Spearman | 0.9762 |
| 固定 10% 合并 Δ | **−2.287e-5** |
| 逐折 Δ | −1.01e-4 / +1.0e-5 / +2.2e-5 / −2.2e-5 / −1.7e-5 |
| 折改善 | 2/5 |

## 解读

- 作为固定 10% 的加法，它失败（2/5 折、合并为负），与此前自建 LM 在 Part 12 上的固定权重结果一致。
- 但项目已有证据（`2026-11-13_fusion_layer_ablation`、`2026-11-12_lm_member_v1`）表明固定权重与真重拟合的去留判断只有 24.3% 同号；这个成员与主选相关 0.976、单独 0.9504，属于"重拟合才可能兑现"的类型，**不能由本表的负结果判死**。
- 因此本目录的结论只有一句：它不能作为固定权重候选；是否进入 P2 的成员池，由全嵌套重拟合决定。

## 附带发现

同一次监控还发现 `goodpjw2008/s6e11-board-model-realmlp-lb-0-95533`（公共 0.95533）——又一级公共 board step，没有配套 OOF。按项目此前对 step F（0.95489、作者自报 OOF −11.7、0/5）的处理，不采用。

## 产物

| 文件 | 内容 |
|---|---|
| `data/` | 数据集原样（lm_oof.npy、lm_test.npy、lm_test_fold0.npy、lm_member.py、README） |
| `scripts/check_lm_update.py` | 固定 10% 复算与门槛 |
| `results/lm_update.json` | 全部数字 |
