# S6E11 公开方案二轮检索（2026-11-15）

## 执行摘要

本轮按票数、最近运行、接口评分及 TabPFN／CNN／风险键等专项关键词重新检索，并下载、提取、核查 10 份候选或验证分析。结论是：

- **没有发现值得立即训练、融合或提交的新高分独立方案。** 当前用户确认的公共榜 **0.95424** 保持不变，本轮未生成新提交。
- Digit CNN、pair-risk、Q17＋V21、公开 TabPFN starter／微调均关闭；多种子／十折和 Sadam 数字键＋TabPFN 已经进入当前公开上游或收益不足。
- **Scale-Aware Digit GLM** 是唯一保留的表示假设，但作者明确写明新候选尚未训练，故只列低优先后备，不直接投入完整 15 次拟合。
- 两份独立验证分析共同支持：不要继续在同类公开成员上扫权重、扩 Stacking；最终两份提交更应分别覆盖公共榜取向与 CV 取向。

所有数字均为作者报告或其公开笔记本记录，除特别注明外，**不是本地重新训练或独立复算结果**。公共榜提升不等于私榜提升。

## 检索范围与限制

- 列表来源：`sources/kernels_by_votes.csv`、`sources/competition_by_last_run.csv`、`sources/competition_by_score.csv`。
- 专项覆盖：TabPFN、Digit CNN、pair／risk、scale-aware digit、公开栈与最终选择验证。
- 已排除历史重复：Areeb、Yash、LM Ladder、Aman、Sriram、Alex、旧 RealMLP／TabM、同类树及 GLM 扩池；本轮不把这些旧方案包装成新发现。
- 网页搜索接口曾返回 404，讨论页抓取只得到 Cookie 提示，因此主要使用 Kaggle 官方 CLI 列表及 notebook 原文。早期两次 `RemoteDisconnected` 在间隔后补下载成功，四份剩余高价值资料均已核查，没有遗留未读候选。
- 本轮是公开资料审查，不是本地训练实验；没有把作者 OOF 写成“本地验证”。

## 候选对比

| 方案 | 关键证据 | 是否新独立机制 | 决定 |
|---|---|---|---|
| Digit CNN＋Part 8 | Part 8 单独 0.95235，加 CNN 后 0.95226；soft targets／GEN＋TabICL／attention 首折增量 −0.000022／−0.000003／+0.000011 | 有 CNN，但已公开且对照无增益 | 关闭 |
| TabPFN-3.5 starter | 350k context、4 estimators；只有测试预测，无 OOF／作者分数 | 否；当前上游已有两个 TabPFN | 关闭 |
| Scale-Aware Digit GLM | 父模型 OOF 0.950550250、公共榜 0.95123；新候选明确尚未训练 | 键组合有差异，但 Sameer 有类似实现 | 仅低优先后备 |
| Sameer seeds／folds | 5 seeds OOF +0.00011、公共榜 +0.00000；10 folds +0.00026；组合 +0.00037 | 否；`sameer_glm10f` 已在上游 | 不扩种子 |
| Pair-risk stack | 基线 0.952206，pair 版 0.952159；rank mix 也下降 | 有新交叉，但配对验证为负 | 关闭 |
| Q17＋V21 | 50/50 公开文件融合；OOF 0.952588、公共榜 0.95382 | 否，只是既有文件再融合 | 关闭 |
| Asterios 公共顶部分析 | 0.95390 上 152 个扩展步骤无一通过嵌套门槛；复杂元模型显著负增益 | 验证分析，不是新模型 | 用于停止规则 |
| Kagan Final-Pick Check | 16 个成员叠加 wide stack 全体 −0.00016；最佳单成员 nudge 仅 +0.000018 | 验证分析，不是新模型 | 用于最终双选 |
| Sadam 数字键＋TabPFN | TabPFN 加到数字键 GBDT 仅 +0.00014 OOF、3/5 折，公共榜 −0.00004；总栈 0.95212 | 成员已进入当前公开上游 | 关闭 |
| TabPFN-3.5 fine-tuning | 只有单次 90/10 划分及训练代码，无完整 OOF、无作者结果 | 微调形式不同，但证据不足 | 关闭 |

机器可读版本见 `results/candidate_audit.csv`；notebook 原文及提取文本在 `sources/`。

## 关键判断

### 1. 不再投入同类权重扫描和复杂 Stacking

Asterios 的嵌套检查中，greedy hill climbing 没有超过原 stack；约 80 个去重成员的 LR、按 pairwise AUC 加权、分组专家、分组修正及非线性元模型全部为负，非线性元模型下降 0.00039–0.00056。其 0.95390 扩展测试覆盖 19 个候选成员 × 8 个权重，共 152 步，没有任何一步通过“至少 4/5 外层折改善且均值为正”的门槛。

Kagan 的独立对照也得到同方向结论：16 个 bundle 成员一起加到 wide stack 上下降 0.00016，最佳固定 nudge 只有 +0.000018，属于噪声。这与本地此前多轮“公开池边际饱和”的结果一致。

### 2. TabPFN 不是当前的高收益缺口

Sadam 的完整记录显示，raw TabPFN 单模型可以强于 raw GBDT，但数字键已经显式捕获其主要生成器信号；加入数字键 GBDT 后只剩 +0.00014 OOF，且公共榜反向。当前 Sriram 上游配方已含 `tabpfn_slimypunk_tp1` 与 `sadam_tabpfn_100k_tp3`。因此 starter、更多 context、无 OOF 的微调脚本都不值得本机复跑。

Sadam 文末提到“数字键编码后的 TabPFN”和 text-row GPT，但这些只是下一步想法，没有完整结果；不列为可执行候选。

### 3. Scale-Aware 为什么只保留、不立即跑

新键把“整数长度”与首位／前两位数字组合，和本地 `2026-11-03_digit_te_bag` 中只有 `te_lead1`／`te_lead2` 的键并不完全相同。但 Sameer 公开实现已有 `length×10+首位`、`length×100+前两位`，当前公开上游也包含 Sameer GLM，因此它并非完全空白的新信息。

更关键的是作者明确写明：新 scale-aware candidate **尚未训练**；父模型公共榜仅 0.95123，15 次拟合与 25–45 分钟只是预估。没有真实候选 OOF 前，不为一个可能已被上游覆盖的假设消耗完整训练预算。

## 可执行优先级

1. **现在不训练、不生成新提交。** 保留当前 0.95424 文件及其 SHA-256。
2. **最终两选一采用风险对冲，而非两个同族公共榜文件。** 当前 0.95424 可作为公共榜取向；第二份可评估已归档的 Part 12 wide LM stack（`submissions/submission_best_0.95285.csv`，公开 nested CV 0.952565）。这一步目标是降低私榜选择风险，不是提高公共榜。
3. **Scale-Aware 仅等待真实候选 OOF。** 若作者后续公布完整五折结果，再先核对其相对父模型的逐折增量和与当前上游的重复度；未达明确增益就不复跑。
4. **只有出现“完整 OOF＋新信息＋未进入当前上游”的成员才重启本地筛选。** 先在固定基线上做嵌套或折外增量检查，再决定是否训练／融合，不根据标题分数直接采用。

## 停止清单

- 不为几分之 0.00001 的公共榜变化继续扫描公开文件权重。
- 不扩大同类 GBDT／GLM／LM 宽堆叠，不尝试更复杂的非线性元层。
- 不重复增加 seed，不把 Sameer 十折或 Sadam TabPFN 当作新成员。
- 不复跑 Digit CNN、pair-risk、Q17＋V21、TabPFN starter 或无结果微调。
- 不重启旧 RealMLP／TabM、原始数据合训及已关闭的 Deep EDA 画像方向。

## 证据索引

- Asterios：`sources/s6e11-how-much-of-the-public-top-is-real/s6e11-how-much-of-the-public-top-is-real.txt`，重点第 26–30、1408–1444、1503–1508 行。
- Kagan：`sources/s6e11-final-pick-check-cv-vs-the-public-top/s6e11-final-pick-check-cv-vs-the-public-top.txt`，重点第 6–23、193–220、272–319 行。
- Sadam：`sources/s6e11-digit-keys-tabpfn-publicstack-lb-0-95212/s6e11-digit-keys-tabpfn-publicstack-lb-0-95212.txt`，重点第 10–46、99–119 行。
- Scale-Aware：`sources/s6e11-scale-aware-digit-glm/s6e11-scale-aware-digit-glm.txt`，重点第 6–25 行。
- Digit CNN：`sources/two-stacks-digit-cnn-lb-0-95226/two-stacks-digit-cnn-lb-0-95226.txt`，重点第 4–8、253–257 行。
- Sameer：`sources/s6e11-fraud-seed-and-fold-averaging-measured/s6e11-fraud-seed-and-fold-averaging-measured.txt`，重点第 10–20 行。
- Pair-risk：`sources/s6e11-fraud-pair-risk-stack/s6e11-fraud-pair-risk-stack.txt`，重点第 24–30 行。
- Q17＋V21：`sources/s6e11-from-0-94934-to-0-95382-with-q17-v21/s6e11-from-0-94934-to-0-95382-with-q17-v21.txt`，重点第 127–149、247–260 行。
- TabPFN starter：`sources/tabpfn-3-5-starter-playground-series-s6e11/tabpfn-3-5-starter-playground-series-s6e11.txt`，重点第 72–118 行。
- TabPFN 微调：`sources/s6e11-tabpfn-3-5-fine-tuning/s6e11-tabpfn-3-5-fine-tuning.txt`，全文仅 3 个代码 cell，无完整 OOF 或作者分数。
