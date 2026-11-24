# S6E11 最终两份候选

更新：2026-11-23 21:47（Asia/Shanghai）。本目录只保留当前在册的两份 CSV；历史文件全部保留在 `submissions/`，退役原因登记于 `manifest.json`。

## 一、当前两份

| 顺序 | 文件 | 已提交 ref | 公共分 | 折外证据 |
|---:|---|---|---:|---|
| **1 私榜主选** | `submission_cv_0.95393.csv` | `58705235` | **0.95393** | 全局 OOF **0.9527723622**；比旧主选 `0.95385` 高 **+5.481e-5、5/5 折**（嵌套 +5.513e-5、LOFO 最差 +5.01e-5）；公共同步 **+8.0e-5** |
| **2 公共备选** | `submission_public_0.95567.csv` | `58780904` | **0.95567**（用户实测） | **无匹配 OOF**；只作公共榜对冲 |

私榜主选配方不变：`expit(0.65 × L(旧主选 58507753) + 0.35 × L(davut_wall::stack_all))`，中位权重由四折嵌套选出（`[0.35, 0.40, 0.35, 0.35, 0.40]`）。

新公共备选来自 Areeb 的 V43 quarter-step：在非保护区按 logit-rank 执行 `V43 + 0.25 × (V43−V42)`。下载文件与作者实际评分版本 SHA-256 完全一致，你的提交 ref `58780904` 已实测公共 **0.95567**，比上一公共最高 `0.95555` 高 **0.00012**。它没有匹配 OOF，因此不能据此替换私榜主选。

## 二、近期提交轨迹

Kaggle submissions API 于本轮返回 **44 条记录：43 条 COMPLETE、1 条 ERROR**。

| ref | 文件／说明 | 时间 (UTC) | 状态／公共分 |
|---|---|---|---:|
| `58780904` | **Areeb V43 quarter-step（当前公共备选）** | 2026-11-23 13:46:05 | COMPLETE／**0.95567** |
| `58774346` | `submission_v120.csv` | 2026-11-23 10:52:39 | ERROR／— |
| `58773722` | `submission_experimental_joint.csv`，仅记历史 | 2026-11-23 10:35:06 | COMPLETE／0.95392 |
| `58705235` | **主选＋35% Davut wall stack（当前私榜主选）** | 2026-11-22 05:53:13 | COMPLETE／**0.95393** |
| `58703666` | board 0.95555（已退役，归档保留） | 2026-11-22 05:12:38 | COMPLETE／0.95555 |
| `58643607` | board＋RealMLP（已退役，归档保留） | 2026-11-21 01:06:28 | COMPLETE／0.95536 |
| `58643524` | pjw step G | 2026-11-21 01:04:06 | 0.95498 |
| `58643533` | pjw step F | 2026-11-21 01:04:21 | 0.95489 |
| `58509926` | step E＋10% 旧主选（掉分试验） | 2026-11-18 12:48:01 | 0.95482 |
| `58508624` | pjw step E（已退役） | 2026-11-18 12:10:29 | 0.95487 |
| `58507753` | K1＋0.15×(v5−v28)（旧主选） | 2026-11-18 11:42:19 | 0.95385 |

## 三、最终计分勾选

在 My Submissions 的最终计分选择中确认：

1. **私榜主选：`58705235`**（公共 `0.95393`，OOF `0.9527723622`）。
2. **公共备选：`58780904`**（公共 `0.95567`）。

本轮只核对了提交记录和公共最高文件，**没有刷新榜单排名**；`reference/public_leaderboard_2026-11-22.csv` 中的 `33 / 2,638` 仅是历史快照。截止仍为 **2026-11-30 23:59 UTC**。

## 四、退役清单（原文件均保留）

| 文件 | 公共分 | 退役原因 |
|---|---:|---|
| `submissions/submission_candidate_board_0.95555.csv` | 0.95555 | 被 `58780904`／0.95567 取代，公共 +0.00012 |
| `submissions/submission_candidate_board_0.95536.csv` | 0.95536 | 被新公共备选取代；仅从 `final_selection/` 移出，归档未删除 |
| `submissions/submission_candidate_k1_realmlp_v5_v28.csv` | 0.95385 | 被 `58705235` 取代：OOF +5.48e-5（5/5 折）、公共 +8.0e-5 |
| `submissions/submission_candidate_pjw_step_e_0.95487.csv` | 0.95487 | 公共备选已迭代；重建 OOF 比旧主选低 7.79e-4 |
| `submissions/submission_best_0.95424.csv` | 0.95424 | 无匹配 OOF的历史公共文件 |
| `submissions/submission_cv_0.95379_goodpjw.csv` | 0.95379 | 被后续私榜主选取代 |
| `submissions/submission_best_0.95285.csv` | 0.95285 | Part 12 历史文件 |

## 五、限制

- 社区 seed-42 五折已被反复用于开发决策；主选的配对 bootstrap 区间未计入多轮选择效应。
- 新公共备选 `0.95567` **没有匹配 OOF**，只承担公共对冲作用；不要把它与主选继续扫权重融合。
- 本轮新测的公开 TabPFN-3.5 在当前主选上五折均选择 0 权重，无增量；见 `experiments/2026-11-23_tfm_primary_screen/`。
- 当前没有通过折外门槛的新私榜候选，主选不应被公共高分文件替换。

## 六、校验

| 文件 | SHA-256 | 字节 |
|---|---|---:|
| `submission_cv_0.95393.csv` | `93f1873b029ec73b3fc1f9b2c9810c4aa96c9ef22f5a962d9798588de0b06f8d` | 7,880,557 |
| `submission_public_0.95567.csv` | `60ec5bd11eca0445c3b0b222a2715d3ffeee9594968cbce56061db16d87f5c62` | 7,880,432 |

两份均为 299,984 行、`id,is_fraud` 两列，ID 与 `sample_submission.csv` 逐行一致、唯一，概率有限且位于 `(0,1)`。

```bash
cd <项目根目录>
python scripts/preflight_submit.py final_selection/submission_cv_0.95393.csv \
    final_selection/submission_public_0.95567.csv
```

审计依据：`manifest.json`、`SUBMIT_CHECKLIST.md`、`experiments/2026-11-22_davut_wall_stack_blend/`、`experiments/2026-11-23_areeb_quarter_step/`、`experiments/2026-11-23_tfm_primary_screen/`。
