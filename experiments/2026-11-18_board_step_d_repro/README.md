# goodpjw 公共配方复现与核验（2026-11-18，计划阶段 1）

状态：**step D 链已独立重建，与作者文件排名完全一致；但作者已把 kernel 推进到 v5（0.95489 = step F，折外 −11.7、0/5），当前 CV 支持的是 step E（0.95487，折外 +6.7、4/5）。** 主选不动。

## 一、复现了哪一步

作者 kernel（`goodpjw2008/s6e11-board-model-realmlp-lb-0-95482`，现已改名为 `…lb-0-95489`）在测试行上完全是固定配方：先把 0.95442 建出来，再走 0.95447 / 0.95450 / 0.95479 的 1.5× 与 TabM 台阶，最后套上公开发布的 `STEP_D` 权重。没有任何一步需要拟合，所以可以逐权重重建。

**十项输入全部按作者公布的 SHA-256 校验通过**：

| 输入 | 结果 |
|---|---|
| 5 个钉住的公开 CSV（goodpjw v9、BhuvanNR step10、yekenot PyTabKit v15、PyTorch v28、alexchilton v23） | 全部一致 |
| `rank1_q17_streams.npz`、`wide_lm_stack_nested.npy`、`wide_lm_stack_test.npy` | 全部一致 |
| 70 成员 OOF bank（140 个 npy） | 摘要 **`ddd0b8e8…`** 一致 |
| `tabm_test.npy` / `tabm_oof.npy` | 一致 |
| `STEP_B/C/D` 权重（90 / 90 / 91 个成员） | 与 kernel v5 文本逐字相同 |

## 二、复现结果

| 比较 | 结果 |
|---|---|
| 行数 / ID | 299,984，与作者文件逐行一致 |
| 秩相关（Spearman） | **1.000000000** |
| 数值完全相同的行 | **280,957 / 299,984（93.6%）** |
| 平均绝对差 / 最大差 | 2.8e-7 / 5.7e-5（来自 rank 变换的浮点与近并列顺序） |
| 最大排名位移 | **17 位 / 299,984** |

结论：**配方被正确重建**（排名层面完全一致），差异只出现在近并列交易之间的次序，对 AUC 的影响在 1e-7 量级。

## 三、作者已推进到 v5：这是本轮最重要的发现

| 版本 | 文件 | 公共榜 | 折外 |
|---|---|---:|---:|
| v3 step D | `submission_step_d.csv` | 0.95482 | nested +7.8，5/5 |
| v4 step E | `submission_step_e.csv` | **0.95487** | **+6.7，4/5** |
| v5 step F（= 当前 `submission.csv`） | `submission.csv` | **0.95489** | **−11.7，0/5** |

作者自己在正文写明：step F 是"board step"（只服务公共榜），**CV 支持的是 step E**。所以计划里"复现 0.95482"的目标已经过时，正确的公共备选对象是 **step E（0.95487）**。

## 四、建议

1. 主选保持 `final_selection/submission_cv_0.95385.csv` 不动。
2. 若要用一次提交机会抬公共备选：提交 `submissions/submission_candidate_pjw_step_e_0.95487.csv`（SHA `f42c7c50…`，已过预检），预期公共分 0.95487。
3. **不要**提交 step F（0.95489）：它比 step E 高 2e-5，但折外 −11.7、0/5 折，是纯公共榜台阶。
4. 提交后把回执与分数记进 `final_selection/manifest.json`；若实测与 0.95487 不符，说明作者又改了 kernel，本轮结论作废。

## 五、限制

- 本复现只覆盖测试侧；OOF 侧需要 RealMLP 两版的 OOF（本仓库有 v5/v28，但 kernel 需要的是 PyTabKit **v15**，与 v5 不是同一版本），因此"折外 +7.8/+6.7"这些数字本轮未复算，只作为作者报告引用。
- 0.95482 / 0.95487 / 0.95489 都是**公共榜派生**文件；作者本人也把这些台阶称为 board step，并推荐其 LM Ladder 的 `submission_cv.csv` 作私榜选择。
- 复现脚本用 `data/step_vectors.json`（v3 文本提取）与 `data/step_vectors_v4.json`（v5 文本提取）；两者 `B/C/D` 逐字节相同。

## 产物

| 文件 | 内容 |
|---|---|
| `scripts/reproduce_step_d.py` | 十项哈希校验 + step D 链重建 |
| `results/reproduced_step_d.csv` | 重建结果（299,984 行） |
| `results/repro_report.json` | 校验与链条信息 |
| `data/step_vectors.json`、`data/step_vectors_v4.json` | v3 / v5 文本提取的 STEP_B/C/D 权重 |
| `data/current_notebook_v4.txt` | 当前 kernel（v5）正文提取 |
| `data/author_outputs/` | 作者 `submission.csv`（step F）、`submission_step_c/d/e.csv`、kernel 日志 |
| `data/raw/` | 70 成员 OOF bank 原样（140 npy，摘要 `ddd0b8e8…`） |
