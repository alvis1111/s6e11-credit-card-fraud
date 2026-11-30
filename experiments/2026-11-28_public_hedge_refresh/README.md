# 2026-11-28 公共备选刷新核验：Areeb V26 实测 0.95779（已晋升第二槽位）

状态：**三份今日公开核原件已全部由用户实测提交并确认公共分均为 `0.95779`（较 Dennis V54 的 `0.95748` 提高 `+0.00031`）；选用作者日志哈希逐字节匹配且结构最清晰的 Areeb V26（ref `59054202`，SHA `2461b2ee…`）晋升为当前公共备选 `final_selection/submission_public_0.95779.csv`，其余两份同分归档于 `submissions/`。私榜主选 `58705235`（OOF `0.9527723622` / 公共 `0.95393`）与根目录 `submission.csv` 严格不变。**

## 一、实测结果对比（均无匹配 OOF，仅限第二槽位纯公共对冲）

| Kaggle `scoreDescending` | 提交 ref（UTC 时间） | 文件（原件在 `data/`） | GEM 实测公共分 | SHA-256（前 16 位） | vs 旧备选 V54 (`0.95748`) | vs 私榜主选 (`58705235`) | 处理 |
|---:|---|---|---:|---|---:|---:|---|
| **#2** | **`59054202`**（13:20:48） | `data/areeb_v26_submission.csv` | **0.95779** | `2461b2eebdf84563` | `0.9997187` | `0.9769915` | **晋升当前公共备选**（作者日志 SHA 逐字节一致，18% XGB + 82% alpha-1.5，Dennis 父源） |
| **#1** | `59054177`（13:20:02） | `data/cartoonistbeard_submission.csv` | **0.95779** | `23bbd3d4326a207e` | `0.9997152` | `0.9769172` | 同分归档（`0.87×tarun + 0.13×XGB`，与 Areeb 秩相关 `0.9999993`） |
| **#3** | `59054215`（13:21:04） | `data/dennis_1128eve_submission.csv` | **0.95779** | `1005d23f74e18760` | `0.9997181` | `0.9769732` | 同分归档（Areeb + 8% 截断残差，与 Areeb 秩相关 `0.9999999`） |

三者两两秩相关高达 **`0.9999993 ~ 0.9999999`**，相对旧公共备选 Dennis V54（`0.95748`）实测公共分提升 **`+0.00031`**，且与私榜主选 `58705235` 秩相关仅 `0.9770`，保持清晰的双选对冲分离。

## 二、页面最终计分勾选提醒（极重要）

三份 `0.95779` 提交完成后，Kaggle 页面默认黄色自动选中条落在了两份 `0.95779` 公开探测文件上。必须在 `My Submissions` 页面**手动勾选**：
1. **`58705235`**（私榜主选，OOF `0.9527723622` / 公共 `0.95393`）
2. **`59054202`**（Areeb V26 公共备选，公共 `0.95779`，无匹配 OOF）

## 三、校验与归档

- 三份 CSV 均通过 `scripts/verify_candidates.py` 与 `scripts/preflight_submit.py`：**299,984 行**、`id,is_fraud`、ID 与 `test.csv` 逐行一致、预测值有限且严格位于 `(0, 1)`。
- 归档副本均保留在 `submissions/`：
  - `submissions/submission_candidate_areeb_v26_public_0.95779.csv`（= `final_selection/submission_public_0.95779.csv`）
  - `submissions/submission_candidate_cartoonistbeard_1128_public_0.95779.csv`
  - `submissions/submission_candidate_dennis_1128eve_public_0.95779.csv`
- 旧公共备选 Dennis V54（ref `58998856` / `0.95748`）已从 `final_selection/` 退役，原文件继续保留在 `submissions/submission_candidate_dennis_v54_public_0.95748.csv`。

## 四、文件清单

| 路径 | 内容 |
|---|---|
| `data/areeb_v26_submission.csv` | Areeb V26 原件（ref `59054202`，实测 `0.95779`，作者日志哈希匹配） |
| `data/cartoonistbeard_submission.csv` | cartoonistbeard 原件（ref `59054177`，实测 `0.95779`） |
| `data/dennis_1128eve_submission.csv` | Dennis 11-28 原件（ref `59054215`，实测 `0.95779`，proof JSON 哈希匹配） |
| `data/provenance/` | 三个公开核的 `kernel-metadata.json`、日志、proof JSON 与用户提交截图 `submission_result_2026-11-28.png` |
| `scripts/verify_candidates.py` | 独立复核脚本（格式、ID、SHA、秩相关） |
| `results/verification.json` | 结构化核验结果 |
| `submission_record.json` | 官方 API 提交记录（`59054202` 及两份同分记录） |
