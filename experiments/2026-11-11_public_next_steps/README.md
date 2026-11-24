# 其余公开方案核查与下一步（2026-11-11）

> **状态更新（23:40，后续实测推翻本文两处前提）**
>
> 1. 本文写作时"已确认最佳仍为 0.95300"，现在不再成立：第 1 项建议已执行 —— Areeb 文件于 14:33 UTC 提交（ref `58241082`），公共榜 **0.95347**（+0.00047），已归档 `submissions/submission_best_0.95347.csv` 并设为根目录 `submission.csv`。复现与证据见 `experiments/2026-11-11_lm_ladder_095346/`。
> 2. 上游 0.95346 配方（ref `58241233`）实测 **0.95346**，gb10 变体（ref `58241251`）实测 **0.95347**：三个 0.95347 文件在公共榜上无法区分。
> 3. 第 2 项（Yash）本轮已拉全 kernel 输出并核验：`submission_wide_x2.csv` SHA-256 `2ad5c085a7e60ab917c2bd18b7a79f39c2fe2eb65f2728b03e4b15d0fee31a63`，与作者 `submission.csv` 字节一致；299,984 行、ID 与 `sample_submission.csv` 逐行一致、有限、范围 `[3.3e-6, 1.0]`。与当前最佳 Spearman **0.998232**、top-500 重合 **94.2%**。**未提交**：作者 0.95306／独立复核 0.95305 均低于已确认的 0.95347，且 `oof_predictions.csv` 只含本 notebook 自己的 8 个成员列，宽堆叠的 nested OOF 确实没有写盘，提交只能复述一个已知更低的数。
> 4. Dariush 九模型库已从"看作者数字"升级为本地实测：Part 12 基线上 10%／5% 两个固定权重 **9 个成员全部为负**（最好 -0.8e-6），见 `experiments/2026-11-11_golem_screen/`。
> 5. 该 notebook 的 D.4 观察值得保留：两个独立堆叠在训练 OOF 上相差 21e-4，在测试行上相差 79e-4 —— 测试侧的生成方式差异远大于训练侧能验证的差异。这也是本轮拒绝"把两个测试文件按猜的权重混合"的依据。
>
> 因此本文"下一步"实际收敛为：等 Compact LM／更大 GPT-2 的完整五折，届时按固定 10% 门槛筛选；否则保留已确认的 0.95347。

## 结论

当前已确认最佳仍为公共榜 **0.95300**，配方是 65% Part 12＋35% Part 9 的 test-only rank-logit 融合，严格匹配当前 testbag 的 **OOF=None**。本轮只调研和筛选，没有生成新候选，也没有修改任何根目录提交。

下一步只保留两个固定配方，不扫权重：

1. **公共榜优先：Areeb 0.95347。** 桌面根目录已有与作者输出哈希完全一致的文件，格式已核验，可直接提交一次作为 best-public 候选。
2. **验证优先：Yash 双宽堆叠 0.95306。** 作为独立宽堆叠平均候选；作者报告 nested CV 0.95262，本地尚未重建其 OOF。

当前 0.95300 保留为对照。若最终只能保留两份，可在提交上述两者后，用 Areeb 的公共榜候选搭配 Yash 的 CV-backed 候选；在此之前不替换现有最佳记录。

## 1. Areeb：Three Ladders, Two Steps

- 来源：`areebbb/s6e11-three-ladders-two-steps-lb-0-95347`
- 作者报告公共榜：**0.95347**；不是本地成绩。
- 输入：Strike 10、Strike 9、当前 megayak LM、Compact LM seed 7 fold-0、MLP bag、GB bag。
- 所有输入先变换为 `logit((rankdata(x)-0.5)/n)`，固定公式为：

```text
B     = A + 0.6(A-F) + 0.12(LM-F) + 0.06(L7-F)
score = B - 0.05(MLP-F) - 0.025(GB-F)
```

- 源码固定六个输入 SHA-256，并声明输出 SHA-256 `ae59376b63430546477c957f1caf1c39670409d346bdcb2936671a18f5082992`。同步时发现桌面根目录 `submission.csv` 在本轮前已是该文件；复制到工作区后，其 SHA-256 与作者声明完全一致，299,984 行、ID 顺序与唯一性、有限值和概率范围均通过核验。本地没有从六个输入重新复现，但已核验现有输出文件。
- **优点：** 无需训练或再次复现，现有文件可直接提交；在本轮已核查方案中作者公共榜最高。
- **风险：** Strike 9／10 和阶梯没有匹配 OOF。作者自己报告，相近的树／LM 步骤在 Part 12 OOF 上下降，并明确建议把该文件作为 best-public，与 CV-backed 文件搭配。
- **决定：** 只提交这一固定文件一次，不继续调整 0.6／0.12／0.06／0.05／0.025，也不叠加其他方向。

## 2. Yash：278 模型宽堆叠＋Part 12

- 来源：`yashteotia/s6e11-beginner-expert-lb-0-95306`
- 作者报告：278 个去重模型、27 个来源、18 位作者；其宽堆叠 nested CV 约 **0.95260**。与 goodpjw2008 Part 12 等权平均后 nested CV **0.95262**、公共榜 **0.95306**。这些均为作者报告，本地未重算。
- 最终公式：分别对 Yash wide 和 Part 12 做 rank-logit，再等权平均并排名。Part 12 本地 OOF 为 **0.9525651344**，所以作者口径下双堆叠只增加约 **0.00005**，主要价值是降低两个独立堆叠在测试侧的方差，而不是大幅提升训练侧 AUC。
- 代码只用真正的单模型 OOF／test 配对，按名称排除 stack／blend／wide 等成品融合，并在共享五折上做元层 nested CV。
- **重要可复现性限制：** `oof_predictions.csv` 和 `test_predictions.csv` 在 Part D 之前保存；Part D 后来产生的 Yash wide nested OOF 没有单独写盘。公开输出可直接提供 test 候选，但不能直接提供完整配对 OOF。严格本地复核需要准备其 27 个来源并重跑 Part D。
- MathsOnChain 的复盘独立提交过该 test 文件，记录公共榜 **0.95305**，同时明确 Yash wide 的 nested OOF 未公开、0.95262 不是他独立重算的。
- **决定：** 可作为第二个固定 test 候选；若取得 `submission_wide.csv` 与 `submission_wide_x2.csv`，先用 Part 12 本地 test 数组检查等权公式和行序。不要把作者 CV 写成本地验证，也不要在当前 65/35 上继续扫 Yash 权重。

## 3. 真正的新成员：等待完整语言模型

goodpjw2008 的 Compact LM seed 7 目前仍只有 `lm7_oof_f0.npy` 与 `lm7_test_f0.npy`，不是完整五折成员。作者说明剩余折和第二个更大的 GPT-2 仍在训练。

这是目前最值得等待的真实增量方向：Yash 的家族消融显示，两只语言模型从宽堆叠移除后 nested CV 下降约 **0.00038**，而大量树和 GLM 已高度重复。

等新模型提供完整 OOF／test 后：

1. 核验行数、行序、有限值、折定义和数组哈希。
2. 在 Part 12 基线上只测固定 **10% rank-logit**，不先扫权重。
3. 至少达到 **+0.00005 且 4/5 折改善**才生成一个候选；否则记录负结果并停止。

## 4. 新出现但不优先的方案

### Compact LM Ladder Updated

`samanyu1808/s6e11-compact-lm-ladder-updated` 将阶梯中的 MegaLM 分量替换为“当前 MegaLM＋GLM-Boost”的等权分量。它报告该分量 OOF 从 0.95043 提高到 0.95185，但也明确说明不能验证完整 Strike 阶梯交互，LM7 仍只有 fold-0。**分量提升不等于最终配方提升**，没有最终公共榜结果，本轮不优先于两个固定候选。

### Dariush 九模型 OOF 库

`dariushafshar/s6e11-9-oof-models-your-model-cv-0-9477` 提供完整 OOF／test 和 fold id，但 nested CV 仅 **0.947672**、最佳单模型 **0.947138**；成员 a、h、i 还存在用被评分折早停所导致的轻度乐观。可用于教学或检查融合代码，不足以成为当前 0.952565 基线上的优先新成员。

### MathsOnChain 复盘

`mathsonchain/s6e11-fraud-what-worked-what-didn-t` 没有提供更高配方，但独立支持“两种独立堆叠平均”的最终选择思路，并系统否定原始数据 teacher、深树、类别权重、更多树／GLM、RealMLP、CharNet、AO-ARM 等继续投入的价值。

## 5. 排除或暂缓

- **goodpjw2008 LM Ladder 0.95346：** 是 Areeb 0.95347 的直接上游，不重复提交。
- **Malyshev 0.95341：** Apex／Strike 9 的 probit-rank 外推，无匹配 OOF，且低于 Areeb。
- **Independent Wide-Stack：** 3% 宽堆叠融合由 0.95343 降到 0.95342，是负结果。
- **Aman Apex：** 本质是 Strike 10 或从 Strike 9／冻结文件继续外推，没有新的已验证成员。
- **Subodh：** 公共榜约 0.95104、OOF 约 0.95061，明显低于当前。
- **旧 RealMLP／TabM／同类树和 GLM 扩池、原始数据加权、旧 TE：** 本地或公开对照均不支持继续投入。

## 执行顺序

1. 直接提交桌面根目录已核验的 **Areeb** 文件一次，记录公共榜，不改权重。
2. 获取并核验 **Yash `submission_wide_x2.csv`** 一个文件，提交一次；若要做严格本地 CV，再单独重跑 Part D。
3. 保留当前 **0.95300** 作为回退，最终选择同时考虑公共榜和私有榜风险。
4. 定期检查 Compact LM／更大 GPT-2 是否发布完整五折；在此之前不增加新训练任务。

## 文件与状态

- 六份原始方案及新增四份方案已下载到 `sources/`，`extract_notebooks.py` 将 notebook 提取为同名文本。
- 最新列表保存在 `sources/latest_kernels_final.json` 和 `sources/latest_datasets_final.json`。
- 结构化判断见 `results/assessment.json`。
- 公开输出下载因连接中断和超时停止，未完成的文件及 `.kaggle-partial` 已删除；没有把部分文件当作可用预测。
- 工作区根目录 `submission.csv` 和两边 `submissions/submission_best_0.95300.csv` 的 SHA-256 均保持为 `e6e3934d84b96c9aaa740d0e9ae826d6012046cd0f5e83690e6a448a9a915b28`。
- 桌面根目录 `submission.csv` 在本轮前已是 Areeb 输出，SHA-256 为 `ae59376b63430546477c957f1caf1c39670409d346bdcb2936671a18f5082992`；本轮未覆盖它，并已将副本保存到 `sources/areeb_ladders/output/submission.csv` 完成格式核验。当前已确认公共榜最佳仍为 **0.95300**。
