# Part 9 OOF 审计与公开新成员筛选

日期：2026-11-11  
状态：审计和固定权重筛选完成；**未生成候选**，当前公共榜 **0.95300** 最佳保持不变。

## 1. Part 9 生成代码与 OOF 结论

本轮直接读取了 goodpjw2008 当前 Part 12 笔记本中保留的 Part 9 完整历史代码，而不是只依据二手描述。关键代码位于原笔记本 cell 99–100、109、113；提取文本见 `sources/part12_relevant_cells.txt`。

Part 9 的测试侧只替换三列：

- `gb_bag5` → `gb_testbag_full.npy`；
- `gbn_bag5_w512` → `gbn_w512_testbag_full.npy`；
- `gbn_bag5_w128` → `gbn_w128_testbag_full.npy`。

作者元数据明确声明这三个文件是**仅测试侧**的全量重训袋化，分别为 14、8、8 个模型的秩平均。Part 9 的 stacker 仍由原来的 OOF 拟合，测试列替换不改变训练侧预测。代码同时给出原五折配方的 nested 对照定义：

```text
part9_nested = 0.5 * nested65 + 0.5 * nested62
```

因此需要区分两个结论：

1. **原五折 stack 的 OOF／nested 对照有明确生成公式，可通过重跑 Part 6–8 的公开 stack 代码重建。** 但 `nested62`、`nested65` 和 `part9_nested` 没有作为独立数组发布；本轮没有重跑这些旧模型。
2. **与 Part 9 全量重训 testbag 严格匹配的 OOF 不能从现有公开文件补齐。** 全量重训使用了全部训练标签，天然没有对应的 held-out 预测。不能用 Part 12 OOF、其他成员 OOF 或上述原五折 nested 对照冒充 testbag 的匹配 OOF。

完整文件清单复核：`s6e11-fraud-series-artifacts` 共 68 个文件，只有 `part9_test.npy` 和三份 testbag 测试数组，没有上述 nested 文件；`s6e11-oof-bank` 共 143 个文件，也未发现它们。故当前 **65% Part 12＋35% Part 9** 仍应记录为 **OOF=None（test-only）**，不能借本次代码审计给它补写一个 AUC。

Alex 的 2026-11-09 公开记录属于二手来源，与上述结论一致：Part 9 公开 nested CV 约 0.95199；增加 Part 9 权重时 nested CV 下降而公共榜上升。该记录把差异归因于全量重训／折平均等测试生成方式的内容明确是**未验证假设**，不是本地独立证明。保存于 `sources/alex_2026-11-09.md`。

## 2. 新公开成员筛选

### Aman Sovereign Vault：完整预测，已实测，未通过

新发现 `amanatar/s6e11-sovereign-oof-test-and-orthogonal-vault`，许可 **CC0-1.0**，提供四组完整五折 OOF／test 配对；Part 12 的 201 成员清单没有 Aman／Sovereign 来源条目。

本地完成以下核验：

- 所有八个预测数组 SHA-256 与 manifest 完全一致；
- OOF 为 699,960 行，test 为 299,984 行，均为有限一维数组；
- 发布折编号与 `StratifiedKFold(5, shuffle=True, random_state=42)` 逐行一致；
- 四个 OOF AUC 均精确复现 manifest。

预先固定只测 **90% Part 12＋10% 新成员** 的 rank-logit 融合，不扫权重、不加入当前 Part 9 组合。通过条件为整体 OOF 增量至少 +0.00005 且至少 4/5 折改善。

| 新成员 | 自身 OOF | 融合 OOF | 相对 Part 12 增量 | 改善折数 | 结果 |
|---|---:|---:|---:|---:|---|
| Newton–Cholesky 12-stream | 0.9524058869 | 0.9525562106 | -0.0000089238 | 1/5 | 不通过 |
| S24 BPE synergy | 0.9433567632 | 0.9524923349 | -0.0000727996 | 2/5 | 不通过 |
| Sovereign dediluted | 0.9525717958 | 0.9525732247 | **+0.0000080902** | **4/5** | 未达到整体门槛 |
| Native log-odds tri-gen | 0.9512494626 | 0.9525317359 | -0.0000333985 | 2/5 | 不通过 |

最强 dediluted 的方向为正，但增益仅约 8.1×10⁻⁶，不能据此生成候选或继续调权。完整逐折结果见 `results/aman_metrics.json`，复现脚本为 `scripts/evaluate_aman.py`。

### Compact LM seed 7：预测不完整，暂缓

`goodpjw2008/s6e11-compact-lm-seed7` 当前仍只有 `lm7_oof_f0.npy` 和 `lm7_test_f0.npy`：OOF 仅 fold-0 的 139,992 行，test 也只来自 fold-0 模型；作者说明其余折仍在训练。它不符合完整五折新成员门槛，本轮未下载大数组、未训练、未生成候选。

作者另一份公共榜 0.95346 的 LM Ladder 依赖无 OOF 的 Strike 10／Strike 9 文件和公共榜阶梯试探，也不符合本轮筛选门槛。

### 其他公开库

`mathsonchain/s6e11-fraud-oof-test-17-single-models` 虽有完整预测，但作者已在 Part 11 的 200 成员 wide pool 上报告：最佳单成员增量仅 +0.000015，七个成员合训反而 -0.00005；本轮不重复同类筛选。最新笔记本和数据集清单保存在 `sources/latest_kernels.json`、`sources/latest_datasets.json`。

## 3. 当前决定

- 不重建旧 Part 6–8 模型来追求一个仍不匹配 testbag 的 OOF 数字。
- 不用 LM fold-0 或无 OOF 的公共榜阶梯文件生成候选。
- 不扩展 Aman 权重搜索，不叠加到当前 65/35。
- 当前 `submission.csv` 继续保留公共榜 **0.95300**，SHA-256 应始终为 `e6e3934d84b96c9aaa740d0e9ae826d6012046cd0f5e83690e6a448a9a915b28`。
