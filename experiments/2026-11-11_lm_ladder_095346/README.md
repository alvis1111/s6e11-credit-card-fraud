# LM Ladder 0.95346 复现与 0.95347 字节级核对

日期：2026-11-11
状态：三个 test-only 候选已生成并核验，**三个都已提交**；0.95347 候选（与 `submission.csv`、gb10 变体同分）已归档为 `submissions/submission_best_0.95347.csv` 并设为根目录 `submission.csv`。

### 提交结果（Kaggle API 读回）

| ref | 文件 | 公共榜 |
|---|---|---:|
| 58241082 | `submission_candidate_three_ladders_095347_test_only.csv` | **0.95347** |
| 58241202 | `submission.csv`（同上字节，重传） | **0.95347** |
| 58241233 | `submission_candidate_lm_ladder_095346_test_only.csv` | **0.95346** |
| 58241251 | `submission_candidate_lm_ladder_gb10_095346_basis_test_only.csv` | **0.95347** |

四个结果与三份公开实现的作者自报分数逐一相同：0.95346 配方给出 0.95346，0.95347 配方（含字节级复现与重传）给出 0.95347。这说明公共榜在这些近似文件上对"同一配方"是确定的，同时说明 **gb10 变体没有带来可测的公共增量**——它在组件级有 5/5 折 OOF 支持（+0.001425），但权重只有 0.12，落到整体分数上小于公共榜分辨率。三个 0.95347 文件之间的差异无法用公共榜区分，选哪一个对私榜而言只能靠 OOF 证据，不能靠这 1e-5 级别的榜面差异。

## 1. 目的与来源

按用户选择，复现公开固定配方 **goodpjw2008 的 LM Ladder Part 1（作者报告公共榜 0.95346）**，不重训、不搜权重。随后核对同族的更高版本 **areebbb 的 Three Ladders, Two Steps（0.95347）**，因为该作者公开了输出文件的 SHA-256，可以做到字节级判定；并额外构造一个只改动 LM 组件、由本地 OOF 支持的变体。

| 来源 | 作用 | 许可 |
|---|---|---|
| [goodpjw2008 / LM Ladder Part 1](https://www.kaggle.com/code/goodpjw2008/s6e11-lm-ladder-part-1-own-lm-step-lb-0-95346) | 0.95346 精确配方 | CC0-1.0（数据集） |
| [areebbb / Three Ladders, Two Steps](https://www.kaggle.com/code/areebbb/s6e11-three-ladders-two-steps-lb-0-95347) | 0.95347 精确配方 + 输出哈希 | 公开 Notebook |
| [amanatar / Strike 10](https://www.kaggle.com/datasets/amanatar/s6e11-strike10-podium-apex-095340) | `submission_095340.csv` | CC0-1.0 |
| [Moran Z / Strike 9](https://www.kaggle.com/datasets/moranzavdi/s6e11-strike9-lb-095330) | `submission_095330.csv` | CC0-1.0 |
| [megayak / target-first LM](https://www.kaggle.com/datasets/megayak/s6e11-target-first-lm) | `lm_test.npy`、`lm_oof.npy` | CC0-1.0 |
| [goodpjw2008 / compact LM seed 7](https://www.kaggle.com/datasets/goodpjw2008/s6e11-compact-lm-seed7) | `lm7_test_f0.npy`、`lm7_oof_f0.npy`、冻结的 `megalm_test_v_nov08.npy` | CC0-1.0 |
| [goodpjw2008 / OOF bank](https://www.kaggle.com/datasets/goodpjw2008/s6e11-oof-bank) | `test_gb_bag5.npy`、`test_gbn_bag5_w512.npy`、`test_gb_bag10.npy`、`oof_gb_bag10.npy` 等 | CC0-1.0 |

作者报告的公共榜分数是他们自己的结果，不是本轮独立取得的官方成绩，也不保证私榜收益。

## 2. 输入核验

全部 12 个输入数组／CSV 的 SHA-256 与公开实现中记录的期望值逐一比对通过（`scripts/*.py` 内断言，任一不符即中止）：

| 文件 | SHA-256（前缀） | 行数 |
|---|---|---:|
| `strike10/submission_095340.csv` | `12b525b8…afc159` | 299,984 |
| `strike9/submission_095330.csv` | `f4a7a4f8…b0ea105` | 299,984 |
| `mega/lm_test.npy` | `3168779b…7687d3` | 299,984 |
| `lm7/lm7_test_f0.npy` | `78af7498…430a369` | 299,984 × 4 × 2 |
| `lm7/megalm_test_v_nov08.npy` | `578c2208…03a4d` | 299,984 |
| `lm7/lm7_oof_f0.npy` | `2e9860d8…d3d27b` | 139,992 × 10 × 2 |
| `bank/test_gb_bag5.npy` | `7d54e5f1…9d45a9bb8` | 299,984 |
| `bank/test_gbn_bag5_w512.npy` | `035d6544…c4e7cb` | 299,984 |
| `bank/test_gb_bag10.npy` | `37e563bd…d8bd4f` | 299,984 |
| `mega/lm_oof.npy` | `181ceac8…2ea981a` | 699,960 |
| `bank/oof_gb_bag10.npy` | `3025fdda…d28d864ba` | 699,960 |

两个 Strike CSV 的 `id` 与 `sample_submission.csv` 逐行一致。npy 数组无显式 ID，行序依据数据集声明为 test.csv 顺序——这一点由第 4 节的字节级匹配间接确认。

## 3. 三个候选

统一变换 `r(x) = (rankdata(x) - 0.5)/n`，`z(x) = logit(r(x))`，系数全部来自公开实现，未做权重搜索。

### A. `submission_candidate_lm_ladder_095346_test_only.csv`（0.95346 原配方）

```text
score = S10 + 0.6*(S10 - S9) + 0.12*(megaLM_frozen - S9) + 0.06*(LM7 - S9)
```

SHA-256 `67808899b9368a88494dcbd74262a15bfb22885ba793bb4914eb9fe824dbedc8`。

### B. `submission_candidate_three_ladders_095347_test_only.csv`（0.95347 原配方，字节级复现）

```text
B     = S10 + 0.6*(S10 - S9) + 0.12*(megaLM_current - S9) + 0.06*(LM7 - S9)
score = B - 0.05*(MLP_w512 - S9) - 0.025*(GB_bag5 - S9)
```

SHA-256 `ae59376b63430546477c957f1caf1c39670409d346bdcb2936671a18f5082992`，**与作者公开的 `OUT_SHA` 完全一致**。这同时反向确认了 A 的代码路径：B 内含 A 的全部分量，只有在此基础上做像素级一致才可能通过。

### C. `submission_candidate_lm_ladder_gb10_095346_basis_test_only.csv`（只改 LM 腿）

```text
score = S10 + 0.6*(S10 - S9) + 0.12*(0.5*(megaLM_current + GB_bag10) - S9) + 0.06*(LM7 - S9)
```

SHA-256 `2db82a84f0e6fe38c9e97add56bc3ec1c62ab3dd208f59809e2a66646b297239`。

保留 0.95346 的全部系数，唯一改动是把 megaLM 腿换成 `0.5*(当前 megaLM + GLM-boost bag10)` 的 rank-logit 平均——即 samanyu1808 的 compact-lm-ladder-updated 的做法，理由是这一改动有完整五折 OOF 支持（见下）。

三个文件均为 299,984 行、ID 顺序与唯一性、有限值、`[0,1]` 范围、结果与 `submissions/` 归档字节一致性全部核验通过。

## 4. 本地 OOF 证据（`scripts/oof_diagnostics.py`）

只能说清三件事，全部使用 `StratifiedKFold(5, shuffle=True, random_state=42)`。

**（1）LM 组件的升级有 OOF 支持。** 复算 samanyu1808 的数字，与其公开值一致：

| 组件 | 五折合并 OOF |
|---|---:|
| megayak 当前 LM | 0.9504282674 |
| GLM-boost bag10 | 0.9514958561 |
| 两者等权 rank-logit | **0.9518530597** |

增量 **+0.001425**，**5/5 折改善**（逐折 +0.001877、+0.001357、+0.000886、+0.001764、+0.001256）。注意这是组件级证据：该腿在最终配方里权重只有 0.12，不构成对整体混合的验证。

**（2）LM7 那一腿在 Part 12 之上没有支持。** 用 LM7 的 fold-0 模型 OOF（仅该折，139,992 行，模型未见过这些行）加到 Part 12 宽 stack 的 fold-0 OOF：w=0.02 时 -1.6e-5、w=0.06 时 **-5.4e-5**、w=0.12 时 -1.2e-4、w=0.25 时 -2.9e-4，单调下降。Part 12 已含 megayak 系列 LM，边际为零甚至为负。这只是单折、且基座不同，不能直接推翻公开配方在 Strike 基座上的表现，但它是本轮唯一能测的 LM7 方向证据，方向是负的。

**（3）"从 MLP/GB 袋退一步"的方向在本地 OOF 里是反号。** 在 Part 12 OOF 上做成员重加权代理检验：

| 成员 | w=-0.05 | w=-0.025 | w=+0.025 | w=+0.05 |
|---|---:|---:|---:|---:|
| gb_bag5 | -1.58e-5 | -6.9e-6 | +5.4e-6 | **+9.4e-6** |
| gbn_bag5_w512 | -1.84e-5 | -8.1e-6 | +6.2e-6 | **+1.0e-5** |

即减法变差、加法略好。这与 areebbb 用 -0.05／-0.025 做减法的方向相反。限制很明确：Part 12 是学习过权重的 stack，事后把一个成员从 stack 里减掉不等于改它的权重，因此这只是一个弱的符号证据，不是对 0.95347 的否证。

## 5. 文件差异

| 对比 | Spearman | top-500 重合 | top-10k 重合 |
|---|---:|---:|---:|
| C vs 当前 0.95300 | 0.998626 | 93.4% | 95.3% |
| C vs 0.95347 | 0.999780 | 98.6% | 98.9% |
| A vs 当前 0.95300 | 0.998483 | — | — |
| B vs 当前 0.95300 | 0.998065 | — | — |

四个文件（含当前最佳）两两 Spearman 都在 0.998 以上，公共榜上 0.95300→0.95347 的差距（4.7e-4）落在"近似文件之间的公共噪声"量级。这也解释了为什么本项目一直要求固定配方、不做权重网格。

成员间的 Spearman（`results/spearman_matrix.csv`）：S10~S9 0.99978，S10~当前提交 0.99759，megaLM~S10 0.97131，LM7~megaLM 0.97870，LM7~S10 0.95438。LM7 确实是这几者中相关性最低的新方向。

## 6. 验证边界

- 三个候选的最终混合 **OOF 全部为 None**：S10 与 S9 是冻结的提交文件，没有发布 OOF；LM7 只有 fold-0，无法给整个混合打分。没有用 Part 12 的 OOF 冒充。
- 第 4 节全部是组件级、单折或代理检验，**不是**对 S10/S9 阶梯本身的验证。
- 单次公共榜改善不证明私榜收益；公共 20% 与私榜 80% 的排序差异在这一量级上不可忽略。

## 7. 复现

```bash
PY="C:/Users/GEM07/AppData/Local/Programs/Python/Python313/python.exe"
"$PY" experiments/2026-11-11_lm_ladder_095346/scripts/reproduce.py          # A + 相关性诊断
"$PY" experiments/2026-11-11_lm_ladder_095346/scripts/reproduce_095347.py   # B，含作者哈希断言
"$PY" experiments/2026-11-11_lm_ladder_095346/scripts/oof_diagnostics.py    # 第 4 节
"$PY" experiments/2026-11-11_lm_ladder_095346/scripts/build_variant_gb10.py # C
```

数据下载（`data/` 内已就位，约 30 MB）：

```bash
kaggle datasets download -d goodpjw2008/s6e11-compact-lm-seed7 -p experiments/2026-11-11_lm_ladder_095346/data/lm7 --unzip
kaggle datasets download -d moranzavdi/s6e11-strike9-lb-095330 -p experiments/2026-11-11_lm_ladder_095346/data/strike9 --unzip
kaggle datasets download -d amanatar/s6e11-strike10-podium-apex-095340 -p experiments/2026-11-11_lm_ladder_095346/data/strike10 --unzip
kaggle datasets download -d megayak/s6e11-target-first-lm -f lm_test.npy -p experiments/2026-11-11_lm_ladder_095346/data/mega
kaggle datasets download -d goodpjw2008/s6e11-oof-bank -f test_gb_bag10.npy -p experiments/2026-11-11_lm_ladder_095346/data/bank
```

完整数字见 `results/metrics.json`、`metrics_095347.json`、`metrics_variant_gb10.json`、`oof_diagnostics.json`。
