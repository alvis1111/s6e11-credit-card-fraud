# 公开 LM 五折更新、0.95390 与 0.95422 固定候选

日期：2026-11-15。当前已确认公共榜最佳为 **0.95422**（Kaggle ref `58373011`，API 读回），已设为根目录 `submission.csv`。

## 1. 数据集更新核查

| 数据集 | 结果 |
|---|---|
| `goodpjw2008/s6e11-target-first-gpt2-seed-2026` | **新增 `gpt2_s2026_test_5fold.npy`**，五个折模型的 log-odds 平均；作者明确推荐替代 fold-0 |
| `goodpjw2008/s6e11-compact-lm-seed7` | 无新文件 |
| `megayak/s6e11-target-first-lm` | 无新文件 |

新数组为 299,984 行 float64，全部有限，SHA-256 为 `cea5f578ddf9118d7ea47ea38e2591ea66102ab2ce9aff37f5586c81adfbaa0e`。本地复算其与 fold-0 的 Spearman 为 0.997725829，与 masaya GPT-2 为 0.993250050，均与数据集 README 一致。

## 2. GPT-2 五折替换候选

原 0.95388 配方已经含有 `s:gpt2_seed2026`，权重为 −0.02172163397492512；旧 bundle 中该成员的排序与 fold-0 文件逐行一致。本轮只把该成员的 test 输入换成五折平均，其余 87 个权重和全部输入不变，没有训练或权重搜索。

候选：`results/submission_candidate_areeb_095388_gpt2026_test5fold_test_only.csv`

- SHA-256：`9eae83311b9e74a3869d147e4f068458809c17eb130190167b1b3627be0dbe12`
- 与原 0.95388 的 Spearman：0.9999989386；Top-500 重合 499/500。
- 最终混合无匹配 OOF；替换只改变测试侧折平均。
- 既有 Part 12 组件检验为 +0.000018700、5/5 折改善，低于 +0.00005 门槛；该数字不是当前 87 成员最终混合的验证分。
- **公共榜实测 0.95388**（ref `58372725`），没有确认增益。

## 3. Aman 0.95390 固定候选（当前最佳）

公开笔记本：`amanatar/s6e11-2nd-order-curved-ladder-probit-lb-0-95390`。直接下载笔记本输出，文件与 Kaggle 日志公布的 SHA-256 完全一致。

候选：`results/submission_candidate_aman_sat_b4_095390_test_only.csv`

- **公共榜实测 0.95390**（ref `58372715`），较原最佳 +0.00002。
- SHA-256：`6d73414ff3d3330020bebbe952177fa1bef3baf242b2748d41da8180311a96a1`
- 299,984 行，ID 与 sample 逐行一致，全部有限且在 [0,1]，预测值无重复。
- 作者日志报告 OOF：0.95388 对应 0.952455，Sat B4 对应 0.952552，增量 **+0.000097**，5/5 折改善。
- 配套 `amanatar/s6e11-curved-ladder-095390-bundle` 当前 API 返回 403，无法下载，因此上述 OOF **仅为作者日志报告，未在本地复算**。
- 已归档为 `submissions/submission_best_0.95390.csv`，作为上一版最佳保留。

## 4. Sriram 0.95422 固定配方（当前最佳）

新公开输入包 `sriram00777/s6e11-pinned-inputs-095422` 与笔记本 `sriram00777/s6e11-top-10-cpu-blend-eda-lb-0-95422` 提供三个固定输入及输出哈希。本地逐一核验输入后，按以下固定公式复现：

```text
rank_fraction(L(reference) + 0.15 × [L(new_neural) − L(old_neural)])
```

候选：`results/submission_candidate_sriram_095422_test_only.csv`

- **公共榜实测 0.95422**（ref `58373011`，API 读回），相对上一版 +0.00032。
- 本地输出 SHA-256：`89a8ac8b963b54465c57c0b34b7cbce58ecb8a93d3f19b9ce254eb889cd6f7c2`，与作者公布**字节一致**。
- 与 Aman 0.95390 的 Spearman：0.9979401275。
- 已归档为 `submissions/submission_best_0.95422.csv` 并设为根目录 `submission.csv`。
- 无独立匹配 OOF。其 0.95417 基线作者明确说明经过公共行调优，部分公共榜增益伴随 OOF 下降；因此不声称私榜同样受益。

## 复现

从项目根目录运行：

```bash
python experiments/2026-11-15_continue_review/scripts/evaluate_updates.py
python experiments/2026-11-15_continue_review/scripts/reproduce_095422.py
```

详细机器可读结果见 `results/evaluation.json`、`results/reproduce_095422.json` 和 `submission_record.json`。脚本会断言当前 0.95388 基线哈希、旧 GPT-2 成员与 fold-0 的排序一致性、Aman 输出与 Kaggle 日志哈希一致，以及 Sriram 三个输入和最终输出哈希。Windows 下显式使用 LF 换行以匹配作者 Linux 输出字节。
