# 2026-11-30 截止前公共备选最终刷新：Kaliden 实测 0.95800（已晋升并锁定最终双选）

状态：**用户已实测提交并截屏确认最终勾选：`kaliden_095801_submission.csv`（ref `59156731`，实测公共分 `0.95800`，较 Areeb V26 的 `0.95779` 提高 `+0.00021`）晋升为最终公共备选 `final_selection/submission_public_0.95800.csv`；`areeb_v32_095799_submission.csv`（ref `59156738`，实测 `0.95799`）归档保留；私榜主选 `submission_cv_0.95393.csv`（ref `59156785` = 原 `58705235` 逐字节相同，OOF `0.9527723622` / 公共 `0.95393`）与 `59156731` 已在 Kaggle 页面手动勾选锁定（公共榜排名升至 89 / 3,685）。**

## 一、实测结果

| 提交 ref（11-30 UTC） | 文件 | GEM 实测公共分 | SHA-256（前 16 位） | Kaggle 勾选 | 处理 |
|---|---|---:|---|---|---|
| **`59156785`**（12:05:11） | `final_selection/submission_cv_0.95393.csv`（= `58705235` 同字节） | **0.95393**（OOF `0.9527723622`） | `93f1873b029ec73b` | **☑ 已勾选** | **槽位 1：私榜主选（不变）** |
| **`59156731`**（12:03:25） | `data/kaliden_095801_submission.csv`（实测 `0.95800`，作者标题标称 `0.95801`） | **0.95800**（无 OOF） | `357fdee1e3faaa2f` | **☑ 已勾选** | **槽位 2：最终公共备选（晋升）** |
| `59156738`（12:03:40） | `data/areeb_v32_095799_submission.csv`（= `asterios` v31 同字节） | 0.95799（无 OOF） | `f161437d63aec7ac` | ☐ 未勾 | 归档保留于 `submissions/` |

## 二、归档与核验

- `final_selection/submission_public_0.95800.csv` = `submissions/submission_candidate_kaliden_1130_public_0.95800.csv`（SHA `357fdee1e3faaa2f…`）。
- `submissions/submission_candidate_areeb_v32_public_0.95799.csv`（SHA `f161437d63aec7ac…`）归档保留。
- 旧公共备选 Areeb V26（ref `59054202` / `0.95779`）已从 `final_selection/` 退役，原件继续保留于 `submissions/submission_candidate_areeb_v26_public_0.95779.csv`。
- 提交与勾选截图已保存至 `data/provenance/submission_result_2026-11-30.png`。
