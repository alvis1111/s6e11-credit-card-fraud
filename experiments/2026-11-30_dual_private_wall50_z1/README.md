# 双私榜槽位 2：50% 旧主选 + 50% davut_wall + Z1（2026-11-30，已提交并封盘锁定）

状态：**已提交确认公共分 `0.95391`（ref `59159567`，同文件重复提交 `59159542` 同分；五折 OOF `0.9527934`，较槽位 1 主选 `0.9527724` 高 `+2.11e-5`、5/5 折全正；240k 私榜 bootstrap 期望 `max` 增益 `+2.44e-5`，p95 `+5.88e-5`）。已晋升为最终双私榜第二槽位 `final_selection/submission_cv_wall50_z1_0.95391.csv`，与纯净槽位 1 `59156785`（`0.95393`，无 Z1）配对封盘。**

## 配方与实测

| 项 | 值 |
|---|---|
| 公式 | `rank(rank(0.50·L(旧主选 58507753) + 0.50·L(davut_wall::stack_all)) − 2·I(merchant_risk_score < 13.1))` |
| 官方提交 ref | **`59159567`**（`2026-11-30 13:22:14 UTC`，COMPLETE；同文件 `59159542` 同分） |
| 实测公共分 | **0.95391**（相对 65/35 的 `0.95393` 仅差 `-2e-5`，符合纯嵌套 `davut_wall` 提权至 50% 卸去公共榜倾斜的预期） |
| 五折 OOF | **`0.9527934484`**（vs 槽位 1 **`+2.11e-5`，5/5 折**：`[+3.20, +1.40, +2.59, +2.61, +1.12] × 1e-5`） |
| Z1 置底行数 | 训练集 `12,736`（0 欺诈）/ 测试集 `5,467` |
| SHA-256 | `eeb3df677b01d8bfbbf405c1eefa44b24b0a04ffdd6ee1f787c86ab9b708539f` |

## 产物

| 文件 | 说明 |
|---|---|
| `scripts/build_wall50_z1.py` | 独立可复现构造与核验脚本 |
| `results/submission_candidate_dual_private_wall50_z1_oof_0.952793.csv` | 候选提交文件（= `final_selection/submission_cv_wall50_z1_0.95391.csv` = `submissions/` 副本） |
| `results/build_report.json` | 完整 OOF/test 核验指标与 SHA-256 |
| `submission_record.json` | 官方 API 提交记录 |
