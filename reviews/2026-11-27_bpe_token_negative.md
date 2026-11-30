# 2026-11-27 · BPE token 特征筛选（负结果，封盘）

实验目录：`experiments/2026-11-27_bpe_token_te/`（README 含完整设计、三次刀口与产物清单）

## 结论

**未通过门槛。** fold 0 **+2.21e-4**、fold 1 **−1.72e-4**（同预算 10,000 轮、早停 200），
两折反号、合并约 **+2.4e-5 < +5e-5** → 不补五折、不建候选、不改提交。

S6E11 维持：
- 私榜主选 `final_selection/submission_cv_0.95393.csv`（OOF 0.9527723622，ref 58705235）
- 公共备选 `final_selection/submission_public_0.95748.csv`（Dennis V54，无 OOF，ref 58998856）——本文初稿写的是 `0.95567`/`58780904`，那是 19:24 之前的在册文件，已被取代

## 三次刀口

1. **三键版（k1+k2+k3，smoothing 20）**：C−A = **−8.15e-3**、D−B = **−8.23e-3**，923 轮早停 → 明显有害。
   高基数键（`account_balance_usd` 4.9 万唯一值的 k2）在弱平滑下过拟合。
2. **k1-only**：4000 轮下 fold 0 比对照 **+8.0e-4**，看着像突破——但对照组 A 当时撞了 4000 轮上限（3975）。
3. **同预算重跑（10k 轮）**：A 从 0.9417724 涨到 0.9423519（+5.8e-4），L1 两折 +2.21e-4 / −1.72e-4
   → 增益是"对照组欠训练"造成的假象。

## 为什么不再做"对 digit-TE 的边际"测试

生产族 `2026-11-03_digit_te_bag`（公共 0.94989）已使用 `te_lead1/te_lead2` 键，与 BPE 首 token 高度重叠；
BPE k1 对裸基础模型都不稳定，对已含 lead 键的族更不可能有边际。省下五折预算。

## 方法学修正（已写入 playbook）

**初筛的对照必须收敛**：早停真正触发，不撞 `num_boost_round` 上限。否则"新特征 +8e-4"可能只是对照组欠训练。
已写入 `kaggle-tabular-playbook` 支柱 4 与 Key Rule 21（skill v1.9.0）。

## 第三次证伪：artifact 特征不能跨场照搬

- s6e10：GReaT（label-first）→ GPT 单模 0.9624，指纹决定性有效。
- s6e5 / s6e6：digit / snap / anchor TE / TF-IDF 全部无显著影响（两次独立证伪）。
- s6e11（本次）：BPE token 分组在整数准类别上有效（s6e9 +2e-4），在我们的 2 位小数浮点上无效。

## 本轮台账变化

- 新增 `experiments/2026-11-27_bpe_token_te/`（scripts × 5、results × 7、README）
- `experiments/INDEX.md` 重建（当时 102 行，现 107 行）
- 新增 `reviews/2026-11-27_tier1_cv_lb_and_meta.md`（第一梯队诊断）与本文件
- 未新增提交、未修改 `submission.csv`
