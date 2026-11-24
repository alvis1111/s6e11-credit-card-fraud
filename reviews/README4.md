# Part 12／Part 9 固定 65/35 公开配方复现

日期：2026-11-11  
状态：候选已由用户确认公共榜 **0.95300**，较上一版提高 **+0.00015**，已设为新最佳。

## 目的与来源

按 `reviews/decision1.md` 的第一优先建议，只复现公开固定配方 **65% Part 12＋35% Part 9**，不展开 60/40、70/30 等权重网格，不重训模型。

来源：[goodpjw2008 / S6E11 Fraud Series Artifacts](https://www.kaggle.com/datasets/goodpjw2008/s6e11-fraud-series-artifacts)，许可 **CC0-1.0**。评审记录中的公开参考榜分为 **0.95300**，这是作者报告，不是本轮独立取得的官方成绩，也不保证本地或私榜收益。

## 输入核验

| 输入 | SHA-256 | 行数 | 类型 |
|---|---|---:|---|
| `wide_lm_stack_test.npy` | `b37471e6c34a50715284e807d68e15e5f3ad033e72400904f27876b24041f8cc` | 299,984 | float64 |
| `part9_test.npy` | `e899205391b8755e82a2ae6b06fb1e026ef29132e4bcdbfad96535d7f5608abd` | 299,984 | float64 |

两个数组均有限且位于 `[0,1]`，Part 9 哈希与评审记录的公开实现完全一致。二者 Spearman 为 **0.9902981473**，秩平均绝对差为 **0.0286715818**，最大绝对差为 **0.3064063417**。

数组不含显式 ID，行序依据数据集的 test.csv 顺序声明；本地 test／sample_submission 仅用于输出 ID 和校验。

## 精确配方

按公开实现的端点约定，而不是替换成其他 rank-logit 定义：

```text
r(x) = (rankdata(x) - 0.5) / len(x)
z(x) = logit(clip(r(x), 1e-7, 1-1e-7))
score = 0.65 * z(Part12_test) + 0.35 * z(Part9_test)
prediction = sigmoid(score)
```

两个输入分别变换后再融合。输出是排序分数，不解释为校准概率。

## 候选与验证边界

- 文件：`submissions/submission_candidate_part12_part9_ranklogit65_35_test_only.csv`
- 行数：299,984
- SHA-256：`e6e3934d84b96c9aaa740d0e9ae826d6012046cd0f5e83690e6a448a9a915b28`
- 已核验：ID 顺序与唯一性、sample submission 一致性、有限值、范围及结果／归档字节一致性。

数据清单中只有 Part 9 测试数组，未找到匹配的 Part 9 OOF／nested 文件。因此本候选 **OOF=None**，仅为“固定公开配方的测试集对照”；没有使用 Part 12 OOF 伪装最终混合 OOF，也不声称本地 AUC 提升。

该候选已由用户确认公共榜 **0.95300**，较公共榜 0.95285 提高 **+0.00015**。现已归档为 `submissions/submission_best_0.95300.csv` 并设为根目录 `submission.csv`，三者 SHA-256 均为 `e6e3934d84b96c9aaa740d0e9ae826d6012046cd0f5e83690e6a448a9a915b28`；旧最佳 `submissions/submission_best_0.95285.csv` 保留。单次公共榜改善不证明私榜收益。

## 复现

```bash
"C:/Users/GEM07/AppData/Local/Programs/Python/Python313/python.exe" "experiments/2026-11-11_part9_65_35/scripts/reproduce.py"
```

完整输入、诊断和候选校验见 `results/metrics.json`。
