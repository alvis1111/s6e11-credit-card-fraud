# 第二份候选：goodpjw board 0.95536（已提交确认，已升为最终备选）

状态：**已提交并确认公共分 0.95536（ref `58643607`，2026-11-21 01:06:28 UTC），已取代 step E 成为最终备选。** 当前榜单 19 / 2,505（快照 01:07:39 UTC，榜首 0.96153）。最终入选应为 `58643607` + `58507753`，且**手动勾选**；若按最后一次提交计分，主选会被排除。

## 文件

| 项 | 值 |
|---|---|
| 本目录 | `data/submission.csv`（作者 kernel 的最终输出） |
| 项目副本 | `submissions/submission_candidate_board_0.95536.csv` |
| SHA256 | `d73c42075ddde3c0f0746482cc42f955cfde9d25d2ec7f6771fc1c43fd5fd2f9` |
| 行数 / 列 | 299,984 / `id,is_fraud` |
| id 顺序 | 与主选逐行一致（699960…999943） |
| 取值 / NaN | 1.6668e-6 … 0.9999983 / 0 |
| 与主选 Spearman | 0.9856888 |
| 与 step E Spearman | 0.9917503 |
| 作者声称公共分 | **0.95536**（kernel 标题），尚未独立验证 |

## 来源与可复现性

`goodpjw2008/s6e11-board-model-realmlp-lb-0-95536`，2026-11-21 00:33 UTC 起运行，00:41 UTC 完成；`kernels output` 下载全部 9 个文件。

**关键交叉验证**：其 `submission_step_e.csv` 的 SHA256 = `f42c7c50720d82cc…`，与我们归档的 `final_selection/submission_public_0.95487.csv` **逐字节相同**。说明作者 kernel 里的 step E 与我们当初采用的 0.95487 是同一份文件，整条 ladder 对得上；最终 `submission.csv` 是其上的 board+RealMLP 混合，不是另起的一套。

## 为什么换

`2026-11-20_second_slot_bootstrap`：如果 OOF 可信，第二份换成谁，对"两份取高"的期望贡献 ≤3e-6；如果公共榜可信，第二份才有价值，且公共分越高越好。所以第二份押"公共榜可信"这一边，同时主选留在名单里。

## 提交结果

| 项 | 值 |
|---|---|
| ref | **58643607** |
| 时间 | 2026-11-21 01:06:28 UTC |
| 公共分 | **0.95536**（与 kernel 标题一致） |
| 榜单 | 19 / 2,505（快照 01:07:39 UTC，榜首 0.96153） |
| 处置 | 已复制为 `final_selection/submission_public_0.95536.csv`，取代 step E 成为最终备选 |

**仍需你完成**：在 My Submissions 里把最终入选设为 `58643607` + `58507753`，并手动勾选；不要让系统按公共分或按最后一次提交自动决定。

## 风险

- 这类调权文件越往后越贴合公共榜；作者自报 step F 折外 −11.7、0/5。0.95536 很可能在私榜上不如 step E。只要主选在名单里，"取两份较高分"使这个风险只作用于第二份。
- 若最终计分规则不是"取两份较高"而是"最后一次选择生效"，本方案不成立——这是 `SUBMIT_CHECKLIST.md` 的 1A。
- 作者可能继续迭代（0.95536 → 更高版本）。若在截止前出了新版本，应当取更晚的完整版本，并重复本页的核验步骤。

## 产物

| 文件 | 内容 |
|---|---|
| `data/submission.csv` | 候选文件（最终混合） |
| `data/submission_step_{b..g}.csv`、`submission_cv_led.csv`、`submission_0p95442.csv` | 作者 ladder 的中间产物，留作溯源；其中 step E 与项目归档逐字节一致 |
| `scripts/watch_and_fetch.sh` | 轮询 kernel 状态并在完成后下载 |
| `scripts/verify.py` | 行数/id/取值/NaN/SHA/相关性核验 |
| `results/verify.json` | 本次核验结果 |
| `logs/watch.log` | 轮询与下载日志 |
