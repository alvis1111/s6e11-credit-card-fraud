# 成对残差修正：交易字段能否改善 K1 的排序（2026-11-18，未通过）

状态：**按评审配置跑完五折，−5.68e-6、1/5 折；把正则放到正常尺度后修正量变大但更差（−1.2e-3、0/5 折）。** 两个方向都不为正，该设计关闭。

## 设计（评审脚本原样，SHA `ae7cb51f…`）

- 基础分固定为 `z = logit(rank(K1))`，不再训练；
- 24 个交易字段：数值列按训练折八分位分箱、类别列原样，`OneHotEncoder(handle_unknown="ignore")` 只在训练折拟合；
- 成对采样：每个欺诈交易配 16 个"分数邻近"负例 + 16 个"全局"负例，按混合抽样概率加权（`1/(0.5 + 0.5·n/width)`）；
- 目标：`mean(weighted logaddexp(0, −(z_pos − z_neg)))` ＋ 岭罚项，L-BFGS-B；
- 五折 seed 42，用全部留出交易算 AUC；门槛：相对 K1 ≥ +5e-5 且 ≥4/5 折。

## 结果一：评审配置

| 项 | 值 |
|---|---:|
| K1 AUC | 0.9526642487 |
| 候选 AUC | 0.9526585656 |
| 合并 Δ | **−5.68e-6** |
| 逐折 Δ | −1.31e-5 / +2.94e-6 / −9.62e-6 / −1.27e-6 / −1.32e-5 |
| 折改善 | **1/5** |

**但这个配置实际上没有做检验**：目标函数是"对约 650 万加权对求均值"＋ `0.5·‖coef‖²`，硬编码的 λ=1 比 sklearn `C=1` 的等效值（`1/(2N)`）强约 7 个数量级。实测每折 3 次迭代就停，`‖coef‖ = 0.012`、修正标准差 0.005（logit 空间），即修正几乎为零——结果等价于"什么也没加"，不能用来判断交易字段有没有信息。

## 结果二：把正则放到正常尺度（同一设计，只改 λ）

| 配置 | 修正标准差 | 合并 Δ | 折改善 |
|---|---:|---:|---:|
| λ=1（评审） | 0.005 | −5.7e-6 | 1/5 |
| λ=1e4/N（≈C=1e-4） | 0.094 | −1.94e-4 | 0/5 |
| λ=100/N（≈C=0.01） | 0.463 | −1.23e-3 | 0/5 |
| λ=10/N（≈C=0.1） | 0.508 | −1.27e-3 | 0/5 |
| λ=1/N（≈C=1） | 0.514 | −1.27e-3 | 0/5 |

**单调**：修正越自由，AUC 越差；唯一"不太差"的情况就是把修正压到近乎为零。也就是说，在这套成对目标下，交易字段学到的重排**不能泛化到留出交易**，而且会把全局排序明显拉坏。

## 判定

- 预注册门槛（≥ +5e-5、≥4/5 折）**不通过**；把 λ 修正后更差。两个方向一致：该设计没有可用信号。
- 不生成测试候选（脚本在未达标时不会写 `submission_candidate.csv`），也没有跑其它分箱、采样比例或模型变体。
- 限制：折已被反复使用，属于探索性验证；采样权重使"窗口宽"的正例贡献大、"窗口窄"的几乎被忽略，这套目标偏向全局分离而非局部重排——这是设计本身的偏置，不是本轮才发现的。

## 产物

| 文件 | 内容 |
|---|---|
| `scripts/pairwise_residual_reviewer.py` | 评审脚本原样（SHA `ae7cb51f…`） |
| `scripts/ridge_scale_check.py` | 同设计，并列五种岭尺度并记录 ‖coef‖ 与修正标准差 |
| `results/reviewer_config/result.json`、`results/reviewer_config/oof.npy` | 评审配置的结果与留出分数 |
| `results/ridge_scale_check.json` | 五种 λ 的合并/逐折/系数范数 |
| `data/pairwise_residual_kaggle_cpu.ipynb`、`data/reviewer_midpoint_result.json` | 评审 notebook 与 50:50 中点结果原样归档 |

## 复现

```bash
cd experiments/2026-11-18_pairwise_residual
python scripts/pairwise_residual_reviewer.py --train ../../data/playground-series-s6e11/train.csv \
    --k1 ../2026-11-17_cv_replay_audit/results/K1_O.npy --out results/reviewer_config
python scripts/ridge_scale_check.py
```
