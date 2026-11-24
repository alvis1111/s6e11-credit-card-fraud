状态：公开方案三轮检索完成；未生成候选，当前公共榜 0.95424 保持不变。

# S6E11 公开方案三轮检索（2026-11-17）

## 执行摘要

本轮重点检查 2026-11-15 之后新增或更新的公开 notebook。通过 Kaggle 官方列表取得 100 个条目，下载并提取 7 份关键原文，另对 Digit Transformer、Sameer 宽池和 Evgeny 六模型方案尝试补取源码。

**结论：没有发现证据足够、值得立即复训或替换当前提交的新独立方案。** 当前用户确认的公共榜 **0.95424** 不变，本轮没有生成候选或提交文件。

真正值得保留的线索只有三个：

1. **goodpjw2008 的 `submission_cv.csv`**：公共榜 0.95379、作者报告 OOF 0.952664。它不是公共榜最高文件，但可能比我方现有 CV 对冲文件（公共榜 0.95285、公开 OOF 0.952565）更值得核验。两者不是本地同协议重算，不能直接宣布替换。
2. **Digit Transformer**：逐位读取数字的新架构，单模型 OOF 0.948239，与已有成员最高秩相关约 0.970；但完整 nested gate 没有可核验结果，暂时不能视为有效增量。
3. **Asterios 的 `submission_extended.csv`**：152 个小步中有 2 个通过 nested gate，但只是将公共榜拟合文件向 OOF 方向修正，公共分未知，也未证明优于我方 CV 文件。

最新 0.95431／0.95432 主要是公开榜方向的再融合。**它们可以作为公共榜取向参考，但不构成新的建模信号，不应仅凭标题分数替换当前双选。**

## 候选核查表

| 方案 | 公共榜与 OOF 证据 | 新信号／重复度 | 本轮判断 |
|---|---|---|---|
| goodpjw2008：Ladder Meets Stack | 主文件 0.95432；step 13 的 replay OOF 为 **−0.000165，0/5 折改善**；另附 CV 文件 0.95379、作者 OOF 0.952664 | 主文件高度依赖公开榜拟合；CV 文件有独立保留价值 | **优先核验 CV 文件；主文件不直接采用** |
| Areeb：Split, Then Push | 0.95431；由 0.95430、0.95427 等公开文件做 logit-rank 投影和外推，无新 OOF | 无新模型，完全是公共文件融合 | 只作公共榜参考，不替换 |
| Asterios：This Score Is Not Real | 主文件为公共榜 steering；扩展文件的 2 个 nested-gated 步骤平均 **+0.000049／+0.000044**，均 4/5 折改善；公共分未知 | 是验证与纠偏，不是新模型；基础 0.95417 本身 OOF 较弱 | 可作 CV 对冲参考，未证明优于现有双选 |
| BhuvanNR：Digit Transformer | 单模型 OOF **0.948239**；与现有成员最高秩相关约 **0.970**；固定权重混合已失败 | 新架构、低相关，理论上比同类树／GLM 更有补充潜力 | **等待完整 OOF／test 与逐折 gate；现在不训练** |
| Alex：Shallow-Tree Stack v32 | 自有 stack 原记录 0.95260，v31 为 0.95277；标题高分文件主要来自公开融合。BPE token 成员 OOF 0.94959，stack 增量均值仅 **+0.000012** | BPE 与父成员秩相关 0.9959，已实测 null；GLM-offset LGB 尚无结果且池内重复高 | 不复跑 BPE；GLM-offset LGB 仅观察下一版 |
| Georgy：GLM-Offset Trees | 当前公开最高记录约 0.95142；GLM-offset 在较早基线上有增益，但完整训练代码和 test 预测未包含 | 多数机制已进入现有公开上游，分数低于当前最佳 | 低优先级，不投入 |
| Davut：What Worked & What Didn't | 纯自有模型最高 0.95178；公共库融合最高 0.95316；V15 CV 0.95260、公共榜 0.95312；V16 结果待下一版 | 仍是数字键 TE、浅树、RealMLP 和已有公共库 | 用于负结果对照，无新增候选 |

## 关键证据

### 1. 公共榜 0.95432 与 OOF 明确背离

goodpjw2008 原文记录：从 0.95430 到 0.95432 的 step 13 在 replayed OOF 上变化为 **−16.5 个 1e-5，即 −0.000165**，五折全部下降；从 version 6 文件累计为 **−0.000315**。作者因此保留单独的 `submission_cv.csv`，并明确说它更适合私榜方向。

这意味着：

- 0.95432 比我方 0.95424 高 0.00008，但不能把这部分解释为泛化能力提升。
- 我方当前 0.95424 也含公共反馈引导成分，不能反向声称它一定更稳；只是本轮没有证据支持为了 0.00008 改动它。
- 若只追求公共榜，可另行复现高分固定配方；若关心私榜，优先看 CV 文件，而不是继续沿公共阶梯外推。

来源：[goodpjw2008 / Ladder Meets Stack](kimi-cite://web?url=https%3A%2F%2Fwww.kaggle.com%2Fcode%2Fgoodpjw2008%2Fs6e11-lm-ladder-ladder-meets-stack-lb-0-95432&text=On%20the%20replayed%20OOF%20the%20member%20step%20is%20-7.2%20and%20step%2013%20as%20a%20whole%20-16.5%20%280%20of%205%20folds%20up%29 "citation")。本地提取：`sources/ladder_meets_stack/s6e11-lm-ladder-ladder-meets-stack-lb-0-95432.txt`，重点第 125–167、225–257 行。

### 2. 最值得核验的是 CV 文件，而不是公共最高分文件

同一 notebook 报告：

| 文件 | 公共榜 | 作者报告 OOF |
|---|---:|---:|
| version 5 的 CV-led 文件 | 0.95387 | 0.952583 |
| 新版 `submission_cv.csv` | 0.95379 | 0.952664 |
| 我方现有 Part 12 CV 对冲文件 | 0.95285 | 0.952565（本地重算公开数组） |

新版 CV 文件将 15% 权重从 megayak LM 移向两个 GPT-2 seeds，作者 nested 评估为 **+0.000073，4/5 折改善**。这是真实 CV 方向的更新，但仍是作者口径，且与我方 Part 12 的本地重算不完全是同一验证链。下一步若要优化第二份最终提交，应先取得该 CSV、固定哈希，并核验其 OOF 组成，再决定是否替换；本轮未执行。

### 3. Digit Transformer 有差异性，但没有通过门槛的证据

BhuvanNR 的融合 notebook 写明：Transformer 单模型 OOF 0.948239，固定权重加入 stack 已失败；公平测试应允许其余 87 个成员同时重调权重，并采用四折选择、第五折评分的 nested gate。

但这段 gate 依赖另一个 GPU notebook 输出的 `oof_tflm_fable.npy`／`test_tflm_fable.npy`，缺失时会直接跳过；说明文字还保留 `[PASSED / NOT PASSED]` 占位符。直接下载该 GPU notebook 又返回 403，因此本轮只能确认“有完整新架构思路和单模型分数”，**不能确认 nested gate 通过**。

来源：[BhuvanNR / Fable & Two Families](kimi-cite://web?url=https%3A%2F%2Fwww.kaggle.com%2Fcode%2Fbhuvannr2006%2Fs6e11-fable-two-families-forecast-lb-0-95426&text=The%20digit%20transformer%20scored%20OOF%200.948239%20alone%2C%20below%20the%20public%20members%2C%20but%20its%20rank%20correlation%20with%20them%20is%20at%20most%200.970 "citation")。本地提取：`sources/fable_two_families/s6e11-fable-two-families-forecast-lb-0-95426.txt`，重点第 445–506 行。

### 4. Asterios 的两步是“纠偏”，不是新的高分模型

最新版本不再是“152 步全部失败”：在 0.95417 文件上，第一步向 mathsonchain 的 `lgb_glmboost` 移 0.05，held-out 平均 +0.000049、4/5 折改善；第二步向 goodpjw 的 `wide stack, no LM` 移 0.05，held-out 平均 +0.000044、4/5 折改善。

但原文也指出，这两步之所以现在通过，是因为 0.95417 文件本身相对 0.95388 已损失约 0.00070 nested OOF；它们是在收回公共榜拟合造成的部分损失。`submission_extended.csv` 与 0.95417 的秩相关为 0.999884，公共分未知且作者预期可能略低。因此它适合用作验证方法参考，不足以替换我方现有 CV 对冲文件。

来源：[Asterios / This Score Is Not Real](kimi-cite://web?url=https%3A%2F%2Fwww.kaggle.com%2Fcode%2Fasteriospanoras%2Fs6e11-lb-0-95428-this-score-is-not-real&text=2%20honest%20steps%20pass%20the%20gate%20on%20top%20of%20the%200.95417%20file "citation")。本地提取：`sources/score_not_real/s6e11-lb-0-95428-this-score-is-not-real.txt`，重点第 2965–3038 行。

### 5. 其余更新没有形成可执行增量

- Alex 的 BPE token TE 是明确 null：父成员 OOF 0.94951，新成员 0.94959，但秩相关 0.9959；三个 split 的 stack 增量仅 +0.000018／−0.000001／+0.000018。v32 的四叶 GLM-offset LightGBM 只有代码，结果留到下一版，且池内已有五个 GLM booster。
- Georgy 的 GLM-offset／GLM-boost 研究记录较完整，但最高公共记录 0.95142，且后期实验的完整训练路径与 test 预测未随 notebook 提供；相对当前 0.95424 没有直接采用价值。
- Davut 的更新再次确认：同类模型扩池收益很小，wide stack 再 stacking 为 −0.00004、2/5 折；V15 全量 70 成员只把混合 CV 提高约 0.00001，公共榜反而略降。这些与本地“公开池边际饱和”一致。

## 建议的下一步顺序

1. **若继续优化最终双选：先核验 goodpjw 的 `submission_cv.csv`。** 固定作者版本、SHA-256、输出身份和 OOF 重建链；只有确认其验证口径与增益后，才考虑替换 `final_selection/submission_cv_0.95285.csv`。这一步是候选审查，不是直接修改最终选择。
2. **若继续寻找自建模型增量：只保留 Digit Transformer 这一新架构假设。** 等完整五折 OOF／test 可获取后，在我方 CV 基线上做 nested gate；没有逐折结果前不投入 GPU 复训。
3. **公共榜高分文件暂不追。** goodpjw 0.95432 与 Areeb 0.95431 都属于高度公开反馈导向的融合；除非明确只要公共榜取向，否则不值得消耗提交次数。
4. **暂停同类扩池。** 不再复跑 BPE token、GLM-offset 同类树、更多 seed／fold、Sameer 式宽池或复杂 Stacking；本地与公开对照均已显示边际饱和。

## 检索限制

- Kaggle 官方票数列表见 `sources/by_votes.csv`；按最近运行和分数排序的请求曾出现超时，未把不完整列表当作完整覆盖。
- Digit Transformer 源 notebook 返回 403；Sameer 宽池与 Evgeny 六模型源码多次因连接中断未下载成功。Sameer 的同类多种子／十折结论已在第二轮核查，Evgeny 标题 OOF 0.951014 低于现有强基线，因此这两项不阻碍本轮主要结论。
- 所有作者分数均明确标为作者报告或 notebook 记录；本轮没有本地重训，也没有把 replay／作者 nested 数字冒充本地独立验证。

## 文件

- `sources/`：下载的 `.ipynb`、提取的 `.txt` 和官方列表 CSV。
- `scripts/extract_notebooks.py`：notebook 文本提取脚本。
- 本轮无 `submission_candidate*.csv`，无提交记录；根目录 `submission.csv` 与 `final_selection/` 均未修改。


## 建议第 1 步的本地核验（2026-11-17，已执行）

`goodpjw2008/s6e11-lm-ladder-ladder-meets-stack-lb-0-95432` 的 `submission_cv.csv` 已取得并核验：

| 项 | 结果 |
|---|---|
| SHA-256 | `0db9a63bf70e120302a818bf96af68c048ff50750b2545c0d2f402a1d57ca71b`（7,880,432 字节） |
| 行数 / ID 顺序 / 唯一性 | 299,984 / 与 `sample_submission.csv` 一致 / 唯一 |
| 取值范围 | `[1.667e-06, 0.999998]`，均匀秩分布（十分位 0.0→1.0） |
| 作者报告 | 公共榜 0.95379、OOF 0.952664 —— **无可重建的 OOF 数组**，本地无法验证 |

与现有两份最终选择的相似度：

| 对比 | 秩相关 | top-100 重合 | top-500 重合 |
|---|---:|---:|---:|
| 新 CV 文件 vs 现有 CV 对冲（0.95285） | 0.994725 | 80 | 440 |
| 新 CV 文件 vs 现有公共取向（0.95424） | **0.997999** | **97** | 480 |
| 现有 CV 对冲 vs 现有公共取向 | 0.991924 | 77 | — |

**判定：不替换。** 理由是"对冲质量"而不是分数：新文件与公共取向那份的重合（0.998、97/100）比现有 CV 对冲（0.992、77/100）更近，作为对冲它分散的风险更少；而它宣称的 OOF 优势（+9.9e-5）只有作者口径，没有可本地重建的验证链。若将来该 kernel 公开 OOF 数组，再按同一门槛复核。

产物：`results/cv_candidate_audit.json`、`scripts/verify_cv_candidate.py`。根 `submission.csv` 与 `final_selection/` 均未改动。
