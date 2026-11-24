# Alex 浅树方案更新核查

日期：2026-11-15

来源：[Alex Chilton — Credit Card Fraud | LB 0.9539 | Shallow-Tree Stack](https://www.kaggle.com/code/alexchilton/credit-card-fraud-lb-0-9539-shallow-tree-stack)，2026-11-15 更新。代码已通过 Kaggle CLI 保存到 `source/`，`notebook_extracted.txt` 为便于审计的文本提取。

## 核查结论

- 标题中的约 0.9539 不是纯自建 Stack 成绩。作者明确说明：自己的 Stack 公共榜为 **0.95260**；`submission_b388_wide10.csv` 是 90% Areeb 0.95388 文件＋10% 自己 Stack，公共榜 0.95386。
- 65% Part 12＋35% 自己 Stack 的公共榜为 0.95305；这些分数均低于当前 0.95424，因此不直接复现或提交该方案。
- 其成员预测数据集在本项目此前已经核查过：Part 12 已包含绝大多数 Alex 成员，真正未进入的三个成员在固定 10% 筛选中全部未通过。本轮没有发现应重新扩池的证据。
- 作者 v30 对 0.95417 公开阶梯的逐步回放显示：公共榜上升 29 个 1e-5，而标记行指标下降 42 个 1e-5。这进一步说明当前高分公共融合不能自动解释为私榜改善；该结果是作者评估，不是本地重新训练所得。

## 可复用的自建线索

方案比较了固定 `smooth=20`、`smooth="auto"` 和 `smooth=100` 的数字键编码：auto 按每个键估计收缩强度，100 提供更重的另一种收缩视图。原项目尚未对现有强数字键 TE 做这两档配对消融，因此新建 `experiments/2026-11-15_digit_te_smooth/`，仅测试 auto／100 两个变体，仍采用两折及 +0.00005 门槛。

本轮不下载旧成员池、不重复旧融合，也不生成提交候选。
