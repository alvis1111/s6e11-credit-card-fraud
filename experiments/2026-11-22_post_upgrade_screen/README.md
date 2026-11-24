# 新主选（0.95393）之上公开信号收尾筛查（2026-11-22，全部未通过）

状态：**在新主选 `58705235`（OOF `0.9527724` / 公共 `0.95393`）上筛查全部 9 项此前未入池公开信号（含 `mojjeed` 种子 42 TPU GPT-2 Storyteller、24 列字段级 LLR 校准偏置残差、`megayak mlp4`、`mayankraaz` 独立预测），全部未过 `+5e-5` 门槛（最优 `+9.13e-6`，其余集中在 `−2.5e-5 ~ +2.3e-6`）。** 不生成候选，双选锁定不变。

## 一、目的

主选升级为 `0.65·L(58507753) + 0.35·L(davut_wall::stack_all)`（OOF `+5.48e-5` 5/5 折、公共 `+8.0e-5`）后，确认社区内剩余尚未测试的高潜力来源是否还能继续推高新主选：
1. `mojjeed/gpt-2-storyteller-on-a-tpu-v5e-8`（种子 42 的 5 折 TPU GPT-2 Storyteller，及其 24 列逐字段 LLR `gpt2tffields_f0..4`）；
2. `davut` Storyteller 种子 2027 额外加权及两粒 Storyteller 种子平均；
3. `megayak/s6e11-realmlp-member :: mlp4_oof.npy`（2026-11-20 新增 4-epoch RealMLP）；
4. `mayankraaz/s6e11-fraud-lab-reproducible-predictions`（2026-11-20 更新独立预测）；
5. 全 24 数值列 1D 硬边界扫描（对比 `train.csv` 与 `original/credit_card_fraud_2026.csv`）。

## 二、结果（严格四折嵌套选权 / 内层选 λ，基线 = 新主选 `0.9527724`）

| 候选信号 | 自身 OOF | 与新主选 ρ | 嵌套 fold-rank Δ | 改善折 | 通过 |
|---|---:|---:|---:|---:|---|
| `megayak::mlp4` | 0.944626 | 0.9235 | −2.52e-5 | 4/5 | 否 |
| `megayak::mlp4_minus_mlp2` | — | −0.1749 | +9.13e-6 | 4/5 | 否 |
| `mojjeed::storyteller_seed42_mean` | 0.950029 | 0.9698 | −2.31e-6 | 3/5 | 否 |
| `mojjeed::storyteller_seed42_lse` | 0.950018 | 0.9694 | −2.11e-6 | 4/5 | 否 |
| `davut::storyteller_seed2027_direct` | 0.950208 | 0.9723 | +7.64e-7 | 3/5 | 否 |
| `storyteller::two_seed_avg_42_2027` | 0.950424 | 0.9734 | +2.27e-6 | 3/5 | 否 |
| `mojjeed::fields_sum` | 0.949923 | 0.9683 | −3.37e-6 | 3/5 | 否 |
| **`offset(new_primary) + 24 字段 LLR`（Platt + L2）** | — | — | **−1.69e-6**（5 折全选 λ=0.1） | 3/5 | 否 |
| `mayank::independent_prediction` | 0.949741 | 0.9777 | −5.01e-6 | 1/5 | 否 |

**全 24 数值列 1D 硬边界扫描**：除已知的 `merchant_risk_score < 13.1`（12,736 行 / 0 欺诈，原始 20k 最低 3.5）外，其余列无大样本 1D 硬边界（次大仅 `distance_from_home_km > 52.77` 的 121 行与 `hours_since_last_txn > 48.1` 的 113 行尾部噪声）。

## 三、解读与判定

- `mojjeed` 种子 42 与 `davut` 种子 2027 的秩相关高达 **0.9904**；上一轮接入 35% `davut_wall::stack_all` 后，Storyteller 这一支的新信息已被吃干，连 24 列逐字段 LLR 残差都退化到最大正则（λ=0.1）且为负（−1.69e-6）。
- 本轮 9 项全部未通过门槛（`+5e-5` 且 `≥4/5` 折），**不生成候选，公开生态内常规成员与特征搜寻正式封盘**。
- 新主选 `58705235`（`final_selection/submission_cv_0.95393.csv`）保持不变。

## 四、限制与数据说明

- 为控制仓库体积（原始下载含 240 MB 未使用的 `test` 数组），`data/` 仅保留复现本筛查所需的组装 OOF 数组与原始元数据，全部 27 个上游原始文件的 SHA-256 完整登记在 `data/inputs_sha256.json`。
- 重跑命令：`python experiments/2026-11-22_post_upgrade_screen/scripts/run_screen.py`（完全独立，不依赖外部目录）。

## 五、产物

| 文件 | 内容 |
|---|---|
| `data/inputs_sha256.json` | 27 个上游原始文件的 SHA-256 与字节数 |
| `data/{megayak,mojjeed,mayank,davut_log}/` | 组装/冻结的 OOF 预测数组与元数据 |
| `scripts/run_screen.py` | 独立复现脚本（9 项嵌套筛查 + 1D 硬边界扫描） |
| `results/screen.json` | 全部逐折指标与边界扫描结果 |
| `logs/screen.log` | 运行日志 |
