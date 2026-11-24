# Digit Transformer 单折试点（2026-11-18）

状态：**单折门槛未通过（AUC 0.9437 < 0.9450；固定 90/10 融合 −1.43e-4）→ 不补齐五折，停止自训，锁定现有双选。**

## 一、为什么做这一条

现有成员全部把数值当浮点数：树、GLM、RealMLP、EBM、GPT-2 序列化都建立在"值"上。唯一与"字面数字"有关的是小数位/数字键 TE，它们是**统计特征**，不是端到端学习的字符表示。

本试点检验一个表示假设：**原始 CSV 文本里的整数位、小数点和 2 位小数，按位置排列后，含有浮点数值特征没有的生成器指纹**；一个直接在字符上做注意力的模型可能提供与现有成员不同的误差结构。

这是低胜率试验。公开可查的最好单模型量级在 0.948–0.950（作者报告，未复算），明显低于当前主选的 OOF 0.9527175532。它能提供的唯一价值是**互补性**，不是自身分数。

### 关于"复现 Digit Transformer"

用户提到的公开版本（单模型约 0.948239）在本轮检索中无法定位：`kaggle kernels list -s "S6E11"` 抓取的 403 个 notebook 中无 `Digit Transformer` 条目，`digitformer` / `digit-level` / `char-level` 检索均为空，网页检索也无对应项。因此本轮是**按同一表示思路的自建实现**，架构在下面固定写死；0.948239 记为未核实的外部声明，不作为对照数字。

## 二、固定设计（运行前写死）

| 项 | 设定 |
|---|---|
| 外层折 | 社区 `StratifiedKFold(5, shuffle=True, random_state=42)` 的 **fold 0**；训练 559,968 行、验证 139,992 行 |
| 内层早停 | 从训练部分分层取 10%（seed 2026）；外层 fold 0 只用一次，不参与早停或调参 |
| 数值字段 | 13 个，全部读原始 CSV 文本（`dtype="string"`，不经 float 重排） |
| 字符词表 | `0-9` → 1–10，`.` → 11，PAD → 0；长度 8（最长字段 8） |
| 位置编码 | 字段内字符位置 0–7 的可学习嵌入（整数位在最左、小数点在原位、小数位在其后） |
| 字段内编码 | char emb 16 + pos emb 16 → Conv1d(16→32, k=3) → GELU → 时间维 max-pool → 32 维 |
| 跨字段 | 24 个字段 token（13 数值 + 5 类别 + 6 布尔）+ CLS；类别/布尔用各自取值嵌入；所有 token 加字段嵌入 |
| Transformer | 3 层，d_model 96，4 头，FFN 192，dropout 0.1，pre-norm |
| 输出 | CLS → LayerNorm → Linear(1) → logit |
| 损失/优化 | BCEWithLogits；AdamW lr 2e-3，wd 1e-2，cosine 到 0，batch 2048，最多 20 epoch，早停 patience 3 |
| 精度 | bf16 autocast（RTX 5060） |

不做的：不加数值浮点特征、不加 TE、不换架构变体、不做超参搜索。一个配置，跑了就是它。

## 三、单折门槛（先写后跑）

| 条件 | 门槛 | 不过怎么办 |
|---|---|---|
| 自身单折 AUC | ≥ **0.9450**（主选同折约 0.9518，允许低 7e-3） | 表示太弱，停止 |
| 与主选的折内 Spearman 相关 | < **0.995** | 误差同源，无互补空间，停止 |
| 固定融合 | `0.9×L(主选) + 0.1×L(digit)`，L 为折内 rank-logit，**只此一个权重** | — |
| 融合增益 | 同折 Δ ≥ **+1.0e-4** | 不补齐五折 |

只有三条同时满足，才用**同一架构、同一超参**补齐五折；五折阶段仍按项目门槛：合并 OOF ≥ **+5e-5** 且 ≥ **4/5 折**改善，否则彻底停止自训路线，锁定现有双选（`submission_cv_0.95385.csv` / `submission_public_0.95487.csv`）。

单折门槛定为 +1e-4（最终门槛的两倍），因为单折的逐折噪声远大于五折合并值；单折 +5e-5 不足以支撑任何结论。

## 四、本轮不产生的东西

- 不生成提交 CSV，不改 `submission.csv` / `final_selection/`，不与公共榜互动。
- 不扫融合权重，不试第二种融合方式。
- 如果单折不过，本目录只留负结果与日志。

## 五、结果（2026-11-18，已运行）

| 项 | 数值 |
|---|---:|
| 外层折 | fold 0，验证 139,992 行，正例 1.669% |
| 训练 / 内层早停 | 503,971 / 55,997 行（内层只用训练部分） |
| 模型 | 236,129 参数；最佳 epoch 7；共跑 11 epoch；训练约 2 分钟 |
| Digit Transformer 单折 AUC | **0.9437193382**（内层最佳 0.9461312158） |
| 参考＝主选同折 AUC | **0.9517379242**（完整 OOF 0.9527175532，脚本内断言一致） |
| 折内 Spearman 相关 | 0.9444（Pearson 0.9192） |
| 固定 90/10 融合 | 0.9515948063，**Δ = −1.4312e-4** |
| 配对 bootstrap（1000 次） | Δ 中位 −1.4046e-4，90% 区间 **[−2.675e-4, −9.12e-6]**，4.2% 重采样为正 |

### 门槛判定

| 条件 | 门槛 | 实测 | 通过 |
|---|---|---:|---|
| 自身单折 AUC | ≥ 0.9450 | 0.9437 | ✗ |
| Spearman 相关 | < 0.995 | 0.944 | ✓ |
| 固定融合 Δ | ≥ +1.0e-4 | −1.43e-4 | ✗ |

**未通过，且不是权重问题。** 权重诊断（探索性，选择发生在筛选折上，不构成采纳证据）：w = 0.01 / 0.02 / 0.03 / 0.05 / 0.08 / 0.10 / 0.20 / 0.50 的 Δ 分别为 −7.98e-6 / −1.77e-5 / −2.96e-5 / −5.51e-5 / −1.03e-4 / −1.43e-4 / −4.27e-4 / −2.12e-3，单调下降，最优权重是 **0**（不融合）。

按预注册协议：不补齐五折，停止自训路线，锁定现有双选（`final_selection/submission_cv_0.95385.csv` 主选 / `submission_public_0.95487.csv` 备选）。本轮未生成任何提交文件，未改动 `submission.csv`。

## 六、这个负结果覆盖什么、不覆盖什么

- **覆盖**：本目录这一配置（24 字段 token、3 层 96 维、236k 参数、字符卷积 + 跨字段注意力）+ 固定小权重 rank-logit 融合。在这个配置下，模型在折内与主选的相关性只有 0.944，但低了 8.0e-3，任何权重都是负贡献。
- **不覆盖**：
  1. 用户提到的公开版本（单模型约 0.948239）——本轮检索不到对应 notebook，**没有复现，也没有测过它的融合**。上面的权重曲线不能直接当作对它的判决。
  2. 更大容量 / 更长训练 / 加入数值幅度 token 的数字模型。单折 AUC 的抽样噪声约 ±0.0033（Hanley–McNeil，n=140k、1.67% 正例），所以"提高 2–3e-3"在单折上难以分辨；但要把 −1.4e-4 翻成 +1e-4，需要模型接近主选水平，不是容量微调的量级。
  3. 重新拟合的 stacker（本轮只测了固定权重融合）。按项目已有记录，固定权重加成与重拟合在成员去留上只有约 24% 同号；若要否掉"数字表示作 stacker 成员"，需要另一轮带 refit 的实验，而不是这条结论的延伸。

## 七、产物与复现

| 文件 | 内容 |
|---|---|
| `scripts/prepare_digits.py` | 原始 CSV 文本 → 字符数组（含输入哈希） |
| `scripts/train_fold0.py` | 单折训练与早停；`--probe N` 为吞吐探针 |
| `scripts/evaluate_fold0.py` | 预注册门槛计算（参考向量 + 固定融合） |
| `scripts/weight_diagnostic.py` | 权重曲线（探索性） |
| `scripts/bootstrap_fold0.py` | 配对 bootstrap 区间 |
| `data/train_tokens.npz`、`data/test_tokens.npz`、`data/digit_tokens.json` | 字符/类别/布尔数组与哈希（test 数组留给可能的五折扩展，本轮未用） |
| `data/inputs.json` | 门槛计算依赖的四个输入（train.csv、K1_O、v5/v28 OOF）的 SHA-256 与项目内归档副本校验 |
| `results/fold0_oof.npz`、`results/fold0_summary.json` | fold 0 的 logit / 概率 / 标签、逐 epoch 曲线 |
| `results/fold0_eval.json`、`results/fold0_weight_diagnostic.json`、`results/fold0_bootstrap.json` | 门槛、权重曲线、区间 |
| `logs/probe.log`、`logs/fold0.log`、`logs/evaluate_fold0.log` | 运行日志 |

```bash
cd C:/Users/GEM07/OneDrive/Desktop/s6e11-credit-card-fraud
python experiments/2026-11-18_digit_transformer_pilot/scripts/prepare_digits.py
python experiments/2026-11-18_digit_transformer_pilot/scripts/train_fold0.py
python experiments/2026-11-18_digit_transformer_pilot/scripts/evaluate_fold0.py
```

