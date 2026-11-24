# 进度复核与公开方案更新（2026-11-11）

结论：文件夹当前最佳为 **公共榜 0.95186**，已经完成 GPT-2、GLM-Boost、残差 MLP 的融合。下一步优先核验 **goodpjw2008 Part 12 的 wide_lm_stack 完整预测对**，再判断是否以它作为新的主要融合成员；现有成员的简单融合方式调整、此前失败的交叉 TE / 短训练 RealMLP 均不优先。

本轮进行了本地文件与预测复核、公开仓库检索和代码审查。没有训练新模型、下载新的公共预测数组或提交 Kaggle。外部榜分是作者公开记录，本轮未独立取得 Kaggle 官方提交成绩。Kaggle 网页和其公开 API 地址未被网页工具成功读取，研究依据主要是作者 GitHub 源码、笔记本存档及 dated logs。

## 一、你的实际进度

| 阶段 | 生产 OOF | 公共榜（项目记录） |
|---|---:|---:|
| 数字键 TE + Stacking | 0.949785419 | 0.94989 |
| TE logit50 | 0.950783764 | 0.95128 |
| 加入 20% GPT-2 | 0.951486621 | 0.95166 |
| 再加入 10% GLM-Boost 秩融合 | 0.951646482 | 0.95179 |
| 再加入 10% 残差 MLP w128 秩融合 | **0.951746360** | **0.95186** |

0.94989 → 0.95186，显示榜分累计提高 **0.00197**。最近两次增量为 +0.00013、+0.00007，继续靠旧成员小幅加权的收益已变小；这不能证明数据上限已达到。

已完成但不建议按原配置重跑：

- GPT-2 权重 20% → 30%：OOF 上升，但公共榜均为 0.95166。
- 四组类别交叉 TE：前两组增量约 +0.0000023 / +0.0000066，未通过门槛，另两组下降。
- 短训练 RealMLP：两折上 5% / 10% / 20% 融合均下降。
- 历史 TabM、原始样本直接拼接、继续增加 EBM 袋数等已有负结果。

文件复核：

- 根目录 submission.csv 与 submissions/submission_best_0.95186.csv 的 SHA-256 都是：
  7910a4d172cf848077c7c08f8eca1bdc7d5d0cb5f64ae818483ea2ea158229ea。
- 299984 行，ID 唯一且与 test / sample_submission 顺序一致，数值有限且在 [0,1]。
- 最新 NPZ 测试预测与 CSV 最大差异为 1.11e-16（文本浮点序列化精度）。
- 按原脚本 float64 输入和运算顺序重建当前两层秩融合，最大差异 0。
- 重算生产 OOF **0.9517463604311548**；已有外层视图 **0.9515835678286411**。
- README 顶部“当前最好成绩”和轨迹表仍停在 **0.95166**；文件尾部和最新实验 README 已记为 **0.95186**。notes/decision.md 是 11 月 2 日旧报告，不能当成当前行动计划。

上述外层视图复用了公共 OOF，不能称为对这些公共成员的独立、完整嵌套确认。详细结果见 local_audit.json，复核脚本在 ../../work/progress_audit_20261111.py。

## 二、新公开方案与可用程度

### A. goodpjw2008 Part 12：第一优先级

- [Part 12 · Wide Stack + 2nd LM](https://www.kaggle.com/code/goodpjw2008/s6e11-part-12-wide-stack-2nd-lm-lb-0-95298)
- [Fraud Series Artifacts](https://www.kaggle.com/datasets/goodpjw2008/s6e11-fraud-series-artifacts)
- [OOF Bank](https://www.kaggle.com/datasets/goodpjw2008/s6e11-oof-bank)

你本地目前只下载了该系列的 gb_bag5、gbn_bag5_w512、gbn_bag5_w128 三组预测。新的 wide stack / wide LM 路线比这三组更广。

已读到的使用代码明确加载 wide_lm_stack_nested.npy 与 wide_lm_stack_test.npy。Aeterna 的代码记录 201 成员（包含完整五折第二个 target-first LM），pooled OOF 约 **0.9525651**；Alex 的 11 月 9 日复核记录约 **0.95257**。本轮未下载文件，尚未验证这些数组、来源拆分或上游“nested”的具体范围。

可核验引用：
- [Aeterna 对 Part 12 的加载代码](https://github.com/Aeterna-Data-AI-ML-Research/Predicting-Credit-Card-Fraud/blob/b2e3b5e6b5c55461012b438c4e9c74e2a74e32ad/scripts/build_v8_part12_rect_slot2.py)
- [Alex 11 月 9 日的实际比较记录](https://github.com/alexchilton/kaggley/blob/f853c61c09e6839d44688cc7a68f665012b933af/s6e11-cc-fraud/docs/cron/2026-11-09.md)
- [Alex 11 月 10 日记录](https://github.com/alexchilton/kaggley/blob/f853c61c09e6839d44688cc7a68f665012b933af/s6e11-cc-fraud/docs/cron/2026-11-10.md)：作者报告 65% Part 12 + 35% 自己 wide stack 的提交为 **0.95305**，提交号 58192341。该记录属于作者自报，不是本轮官方榜单独立核验。

含义：有具体代码和跨作者使用记录支持，把 Part 12 放在下一轮首位比继续扩展现有失败配置更有依据。但不能把外部 .95257 与你的 .95175 相减后当作无偏预期增益。

### B. Alex Chilton 的预测库：适合找遗漏成员

- [公开预测库](https://www.kaggle.com/datasets/alexchilton/s6e11-oof-predictions)
- [源仓库](https://github.com/alexchilton/kaggley/tree/f853c61c09e6839d44688cc7a68f665012b933af/s6e11-cc-fraud)
- [预测发布脚本](https://github.com/alexchilton/kaggley/blob/f853c61c09e6839d44688cc7a68f665012b933af/s6e11-cc-fraud/tools/publish_oof.py)

11 月 10 日作者发布日志记录 **38 个成员、76 个数组文件**。发布脚本保留按 train / test 行序的配对预测及 oof_manifest.json，并按模型、输入、代码、设置做指纹；许可元数据写 CC0-1.0。适合检查数字 CNN、不同特征视图等你尚未纳入的成员。实际新增信息需要与 Part 12 去重后再判断，不按文件数量或模型名字估计收益。

作者自己的对照显示“加入更多预测库，元层留出 AUC 提升而公共榜下降”的情况，因此不能把模型池越大越好当作规则，也不能把低相关本身当作有增益的证据。

### C. 0.95330 / 0.95331 公共提交：参考边界

- [Grandmaster Ladder 作者仓库](https://github.com/Aeterna-Data-AI-ML-Research/Predicting-Credit-Card-Fraud/blob/b2e3b5e6b5c55461012b438c4e9c74e2a74e32ad/README.md)
- [0.95330 笔记本源码](https://github.com/Aeterna-Data-AI-ML-Research/Predicting-Credit-Card-Fraud/blob/b2e3b5e6b5c55461012b438c4e9c74e2a74e32ad/notebooks/lb_095330/s6e11-grandmaster-ladder-lb-0-95330.ipynb)
- [Kaggle 笔记本](https://www.kaggle.com/code/moranzavdi/s6e11-grandmaster-ladder-lb-0-95330)
- [PCCF 仓库](https://github.com/elm-as/PCCF)

Grandmaster Ladder 作者称 0.95330（提交号 58151250）。笔记本实际加载冻结 CSV 并校验 SHA，**不重训完整方案**；公开发行物没有与该最终 CSV 配套的完整 OOF。部分后续方案继续融合这一文件，PCCF README 声称 0.95331，但其自身浅树训练表约 0.9486，不能误读为单靠那个浅树代码取得 0.95331。

可用于了解上游来源及公开榜现状；不把这种冻结 CSV 当成一个已经通过本地验证的新成员。精确最后一步的榜分提升来自多次公共榜试探，也不能解释为私榜提升保证。没有在本轮下载或提交它们。

### D. 数字前缀方案与负结果清单：借鉴想法，重写验证

- [elevenp1gff 的研究记录](https://github.com/elevenp1gff/s6e11-credit-card-fraud/blob/4b40b25fa30e06bf5098f5dfd6fbb282254540bb/README.md)
- [实际数字前缀代码](https://github.com/elevenp1gff/s6e11-credit-card-fraud/blob/4b40b25fa30e06bf5098f5dfd6fbb282254540bb/code/s6e11_grid.py)

作者报告最终公共榜 0.95302，主要融合公开 wide stack、自建成员和 GPT-2；自己的 54 点超参网格和大量一般特征工程未带来稳定新收益。这与本地浅树/数字 TE 已强的状态相符，但其“所有权重拟合都失败”“特征已不可分”等结论超出证据，不能泛化。

代码中先全局构建 OOF TE，再在同一划分训练树。对某个模型折而言，其训练行的编码可能使用该折验证标签，存在间接泄漏；全局 y.mean() 也使用全部标签。不能把它的 TE-CV 分数作为严格外层验证，也不要直接运行该流程替代你的折内编码。

可移植的有限假设：在当前 24 逐值 + 36 多尺度键基础上，增加尚未覆盖且非重复的整数前缀 3/4 位，保持原始 CSV 精度，单独检查 smooth=50/100 的收缩强度。两位小数之后补零不增加信息；先按键分区去重，再训练。继续使用本地 inner-training fit_transform / validation transform 协议。

## 三、本轮已经排除的低成本改动

固定 top-level 系数 0.81 / 0.09 / 0.10（TE+GPT 组合 / GLM-Boost / residual MLP），只换聚合方式：

| 聚合方式 | OOF | 相对当前 | 改善折数 |
|---|---:|---:|---:|
| 当前两层秩融合 | 0.951746360 | 基线 | — |
| 一次性秩融合 | 0.951746550 | +0.000000189 | 3/5 |
| 原概率转 logit 后一次性融合 | 0.951758794 | +0.000012433 | 4/5 |
| rank-logit 一次性融合 | 0.951744793 | -0.000001567 | 2/5 |

都未达到此前 +0.00005 扩展门槛。没有据此生成新提交。这是复用既有 OOF 的小范围探索，不是独立验证。不能仅因为别人的某个方案 logit 更好，就推断你的当前组合一定能靠切换融合空间提升。

## 四、下一轮实施顺序

1. **获取并冻结 Part 12 的完整 OOF / test 配对。** 记录版本、许可、文件哈希、输入 ID / 顺序、fold 定义与训练范围。核验 699960 / 299984 行、finite、概率或 log-odds 类型、本地 AUC 与作者记录相符；检查 OOF 是否全覆盖，不能以填零 / 复制别的模型补全缺折 LM。长度和 AUC 相符本身不足以证明行序，优先哈希或显式 ID。
2. **以当前 0.95186 作为比较基线。** 预先固定 Part 12 权重 0%、50%、80%、100% 四点；统一使用一个明确的分数变换（例如 rank-logit 的开区间秩），记录与当前原配方的配对 AUC 和各折变化。包含 Part 12 单独基线，避免强新成员只以 10% 加入旧组合而被稀释。权重测试仍属于探索，复用公共 OOF 的第二个视图不是独立确认。
3. **优先生成一个通过筛选的候选。** 总体增量达到既有门槛、至少 4/5 折方向一致且无来源/行序问题时，选择一个简单配方；只有实际提交后才能写新公共榜成绩。
4. **再检查未覆盖家族。** 依据 manifest、哈希及预测相关性对 Alex 库与 Part 12 去重，最多先挑 2–3 个有不同输入或架构的候选；比较加入新主组合后的增量，不只看它们的单模分数。
5. **最后才做本地新训练。** 首选非重复的数字前缀 / TE 收缩对照，两折筛选通过再扩展。暂不重复原配置 RealMLP、交叉类别 TE、TabM，暂不从头训练 GPT-2 或扩大 Optuna 网格。

本轮推荐的是“先验证更强的公开预测组合，再测你的本地成员是否补充信息”。外部 0.953x 记录不代表本地一定达到同样分数。

资料文件位于 sources/；报告与审计写在 Codex 工作目录，桌面项目未修改。

