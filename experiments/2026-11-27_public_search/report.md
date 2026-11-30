# S6E11 公开方案复查（2026-11-27）

## 结论

**找到了作者报告分数更高的公开 notebook，但没有找到证据足够、可替换当前私榜主选的新方案。Sean Lee 的公开 CSV 已由 GEM 实测为 0.95127，不再是高分候选。**

本轮合并近期、分数、投票清单，共检查 211 个唯一 notebook ref，其中 76 个相对 11 月 24 日清单为新 ref。新 ref 包含改 slug 的旧 notebook，不能全部视为新机制。

## 高公共分结果

| 类型 | 来源 | 公共 ROC-AUC | 可以复现什么 | 私榜证据与限制 |
|---|---|---:|---|---|
| 排行榜记录 | Jason Seol | 0.97051 | 本轮未找到对应公开代码或预测文件 | 只能确认排行榜成绩，不能称为公开方案 |
| 排行榜记录 | Dharun MK | 0.96710 | 本轮未找到对应公开代码或预测文件 | 同上 |
| 排行榜记录 | Weni Mohamed | 0.96487 | 本轮未找到对应公开代码或预测文件 | 同上 |
| 排行榜记录 | Sean Lee | 0.96474 | 未找到能复现该分数的公开代码或提交文件 | 与下方公开 CSV 不能视为同一份可复现提交 |
| 公开预测文件 | Sean Lee，`first-top-50-for-yall` | **0.95127（GEM 实测）** | 已下载 `submission_cv_ensemble.csv`；299,984 行，ID 顺序与样本提交一致，数值有限，无匹配 OOF | **实测未复现 0.96474，排除出高分候选**；外部训练侧回放也低于该复盘作者主文件 |
| 公开 notebook | Rishabh，Beginner to SOTA Guide | V16：0.95727（作者报告） | 五个公共高分文件的 rank-logit consensus、tail shrinkage、扩展 zero-fraud zones | 无匹配 OOF；最新 V17 代码注释写的是“Target LB 0.95729+”，所以 0.95729+ 是目标，不是本轮核实的实测分数 |
| 公开 notebook | Areeb，Which Signals Rank Fraud | 0.95701（作者报告） | 80% zone-adjusted leader＋20% clipped extrapolation 的 rank mix，再加低风险规则 | 作者明确说明比较由公共子集决定；1e-5 的增量不足以证明私榜迁移 |
| 公开 notebook | goodpjw2008，Step AG | 0.95687（作者报告） | 基于 244 个已评分公共文件拟合逐行效应，再按建模 fraud rate 重排 | 无 OOF；外部模拟中私有部分下降 0.00028～0.00041，0/45 次改善 |

### 分数口径提醒

- `0.97051／0.96710／0.96487／0.96474`：Kaggle 队伍排行榜记录，不等于已找到可复现的公开提交。
- Sean Lee 数据集的 `submission_cv_ensemble.csv`：**GEM 于 2026-11-27 实测公共分为 0.95127**；不得再标注为 0.96474 候选。
- `0.95727／0.95701／0.95687`：公开 notebook 中作者记录的分数，仍需 GEM 实测才能写入本地已验证成绩。
- `0.95729+`：最终代码写明的目标值，不能作为实测结果。

## 新 OOF 数据筛选

### Xiffly 十一模型包

- 数据：`xiffly/s6e11-eleven-models-oof-0-951227`。
- 报告最终 OOF：0.9512273237824888；最佳 XGB＋frequency 为 0.9511175861。
- 11 个 NPZ 均含长度正确的 `oof_margin` 与 `test_margin`，数值有限。
- 但数组不含 ID 或 fold；模型混用 20 折、5 折及多个不同 shuffle seed。
- **决定：不能按当前 seed-42 五折冻结协议直接融合，不生成主选候选。** 若以后使用，必须先验证行顺序，并建立不依赖错误折对齐的新验证设计。

### Bizziberri 更新版浅树包

仅测试相较上次新增的两个成员，严格沿用原冻结协议：四折选权、留一折验证、fold-rank 增量门槛 +5e-5、至少 4/5 折改善，生产权重只取嵌套权重中位数。

| 成员 | 本地 OOF AUC | 嵌套 fold-rank 增量 | 改善折数 | 生产权重 | 结果 |
|---|---:|---:|---:|---:|---|
| `glmboost` | 0.9507485473 | −0.0000320601 | 0/5 | 0.00 | 不通过 |
| `glmboost_s1` | 0.9506357529 | −0.0000116771 | 0/5 | 0.00 | 不通过 |

没有生成候选 CSV。详细结果位于 `screens/bizzi/`。

## 下一步建议

1. **Sean Lee 公开 CSV 已排除：**实测 0.95127，不再占用公共榜高分候选位置。
2. **若继续冲公共榜：**优先复现 Rishabh 的 0.95727 路径，其次才是 Areeb 0.95701；实测前只记录为作者报告分数。
3. **当前已实测公共备选不变：**ref `58780904`，GEM 实测公共 0.95567。
4. **私榜主选不变：**ref `58705235`，公共 0.95393，OOF 0.9527723622444482。
5. **不再扩大同类模型池：**本轮新增浅树成员失败，Xiffly 又不满足折对齐条件；继续投入同类模型或公共榜逐行重排，当前证据不支持私榜收益。

## Rishabh 历史输出复现补充

已直接取得 Kaggle 保留的 V16、V17 原始历史输出，并保存最新 V18 输出。这里属于**原始输出恢复＋本地格式／哈希校验**，不是本地重新计算公式：V17 固定的 Mirza 输入哈希未在当前公开历史版本中找到，因此没有声称完成本地数值重算。

| 版本 | 文件 | 哈希校验 | 分数状态 |
|---|---|---|---|
| V16 | `rishabh_reproduce/candidates/submission_rishabh_v16_author_report_0.95727.csv` | `8da95ef8…4267ca`，与 V16 日志一致 | 作者报告公共 0.95727，待 GEM 实测 |
| V17 | `rishabh_reproduce/candidates/submission_rishabh_v17_original_output_unverified.csv` | `658e2d8a…93aa3a`，与 V17 日志一致 | 0.95729+ 只是源码目标，待实测 |
| V18 | `rishabh_reproduce/candidates/submission_rishabh_v18_latest_author_output_unverified.csv` | `04c90efb…1167da8`，与最新日志一致 | 最新日志宣称 0.9574+，待实测 |

三份文件均为 299,984 行，列名为 `id,is_fraud`，ID 与样本提交顺序完全一致，预测值均为有限数。均无匹配 OOF。

额外血缘检查：V16 的 SHA-256 与当前 Mirza V10 输出相同；V18 的 SHA-256 与当前 Daoviet V19 输出相同。若其中任一相同文件已经提交过，应避免重复占用提交次数。

建议先只测试 V16，以核实作者报告的 0.95727；V17、V18 是独立候选，不能根据版本号或目标值假定分数递增。

## GEM 实测更新（2026-11-27 19:06）

提交截图 `rishabh_reproduce/submission_result.png` 已确认：

| 版本 | GEM 实测公共 ROC-AUC | 与此前 0.95567 的差值 | 已验证文件 |
|---|---:|---:|---|
| V16 | **0.95727** | +0.00160 | `submission_rishabh_v16_public_0.95727.csv` |
| V17 | **0.95726** | +0.00159 | `submission_rishabh_v17_public_0.95726.csv` |
| V18 | **0.95740** | **+0.00173** | `submission_rishabh_v18_public_0.95740.csv` |

**新的公共备选为 Rishabh V18，实测 0.95740，SHA-256 为 `04c90efb29839b9b87b97563f8246764234aa9064372c2c9d4f51e4211167da8`。** 此前 ref `58780904` 的 0.95567 降为旧公共备选。

V17 比 V16 低 0.00001，说明版本号或作者目标值不保证分数递增。V18 仍无匹配 OOF，因此这次只更新公共备选，**私榜主选 ref `58705235` 不变**。

## Dennis V54 实测更新（2026-11-27 19:23）

GEM 随后再次确认 Rishabh V18 的实测公共分为 **0.95740**，没有重复提交 V18，而是整理并测试了 Dennis V54 原始输出。GEM 于 2026-11-27 19:23 确认其公共 ROC-AUC 为 **0.95748**，与作者报告一致。

- 已验证文件：`rishabh_reproduce/candidates/submission_dennis_v54_public_0.95748.csv`
- SHA-256：`00a6cececb73bced64066c5bb23e185e0ea00d2508b6eb31ed1027aa4fad98e7`
- 本地校验：299,984 行，列为 `id,is_fraud`，ID 顺序与样本提交一致，预测均为有限数。
- 与 Rishabh V18 不是同一文件，预测秩相关系数约为 0.9999635；与 Monya V10 也不是同一文件。
- **新的公共备选为 Dennis V54，实测 0.95748；较 V18 提高 0.00008，较旧公共备选 0.95567 提高 0.00181。**
- Dennis V54 没有匹配 OOF，因此只更新公共备选，**私榜主选 ref `58705235` 不变**。

## Monya V10 实测更新（2026-11-27 19:30）

GEM 确认 Monya V10 的公共 ROC-AUC 也是 **0.95748**，与 Dennis V54 同分，没有新增提升。已保存 `rishabh_reproduce/candidates/submission_monya_v10_public_0.95748.csv`，SHA-256 为 `9500a2e69ca981652bdbc5a257e18410ca72b5a9084e2a2dbab303b4332a6b5e`；299,984 行、ID 顺序及有限预测值均通过校验。

**当前公共备选仍为 Dennis V54（0.95748），Monya V10 作为同分备选保留，不必重复提交。两者均无匹配 OOF，私榜主选不变。**
