# 次数×时间交互特征（2026-11-18，未通过）

状态：**按评审脚本跑完五折，没有增益。** `unusual` 标志单独接 K1 只 +1.5e-7（2/5 折），加进"常见交易"控制模型后为 −4.8e-7（2/5 折），相对 K1 为 −1.1e-5（1/5 折）。四个门槛全部不通过。

## 设计（沿用评审脚本，未改特征构造）

- 特征由 `scripts/check_count_time_reviewer.py` 生成（原样归档，SHA-256 `45a300e2…`）：六个数值字段的对数支持度求"常见交易"标志 `common`；在训练折内按 `hours_since_last_txn` 十分位与 `txn_count_last_24h` 建列联表，用独立性期望/观测比的对数得到 `surprise`，取 `common` 内 80 分位以上为 `unusual`。
- 统计量都只在训练折内计算；训练行做近似留一（`inside` 修正）。
- 模型：`z = logit(rank(K1))` 与两个布尔特征的逻辑回归（C=1、lbfgs、tol=1e-7），五折 seed 42。

## 结果

评审脚本原样运行（其"合并"是把五折决策值直接拼接）：

| 比较 | 合并 Δ | 折改善 |
|---|---:|---:|
| 候选（z+common+unusual）− 控制（z+common） | −3.98e-7 | 2/5 |
| 候选 − K1 | −3.53e-5 | 1/5 |

修正口径后（每折内先 rank 再拼接，另报折内均值）：

| 比较 | 折内均值 | 合并（rank 后） | 折改善 | 门槛 |
|---|---:|---:|---:|---|
| 候选 − 控制 | −4.76e-7 | −4.75e-7 | 2/5 | 不通过 |
| 候选 − K1 | −1.09e-5 | −1.09e-5 | 1/5 | 不通过 |
| `unusual` 单独 − z | **+1.51e-7** | +1.51e-7 | 2/5 | 不通过 |

另外注意：控制模型 `z+common` 本身就已经比 K1 低 **−3.5e-5**，也就是说"常见交易"这个布尔特征先损失了排序，`unusual` 连这部分都没补回来。

## 为什么审计里的 +3% 没有变成 AUC

审计比较的是**同一风险档内**欺诈率的超出（1,459 对预期 1,417，+3%），这是**校准/频率**层面的信号；AUC 只关心排序。若这部分超额在档内是均匀的，K1 的排序已经把它们放在同一位置，加入该特征不会改变任何一对欺诈/正常交易的先后——本轮结果正是这样：频率上确有超出，排序上没有增益。四折为正、一折少 20 笔的那种不均衡，也与"档内近似均匀"一致。

## 判定与后续

- 四个门槛（相对控制与相对 K1 各需 ≥ +5e-5 且 ≥4/5 折）全部不通过 → 该配置关闭。
- 不追加其它分箱、平滑或权重版本；如要再试，必须换一个改变排序机制的假设，而不是同一构造的参数扫描。
- 这些折已经用于发现线索，即使达标也只能算筛选结果；本轮连筛选都没过。

## 产物

| 文件 | 内容 |
|---|---|
| `scripts/check_count_time_reviewer.py` | 评审脚本原样归档（SHA `45a300e2…`） |
| `scripts/count_time_metrics.py` | 同一特征构造，修正合并口径并并列四个变体 |
| `results/count_time_metrics.json` | 四个比较的折内均值 / 合并 / 折数 / 门槛 |
| `logs/reviewer_run.log`、`logs/metrics_run.log` | 两次运行日志 |
| `data/reviewer/count_time_audit.json` | 评审的逐折诊断（SHA `e87da9d6…`） |
| `data/reviewer/numeric_support_audit.json` | 数值支持度诊断（SHA `5964e59f…`） |
| `data/reviewer/agreement_correction_result.json` | 同向调整实验 +1.5e-6（SHA `8ce3bca5…`） |
| `data/reviewer/realmlp_transfer_v28_cached_result.json` | RealMLP 接替实验 −8.96e-5（SHA `6b7a92ef…`） |

## 复现

```bash
cd experiments/2026-11-18_count_time_interaction
python scripts/check_count_time_reviewer.py --train ../../data/playground-series-s6e11/train.csv \
    --k1 ../2026-11-17_cv_replay_audit/results/K1_O.npy
python scripts/count_time_metrics.py
```
