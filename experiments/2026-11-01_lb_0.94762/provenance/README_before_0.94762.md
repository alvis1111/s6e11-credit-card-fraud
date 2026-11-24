# Kaggle Playground S6E11 — Predicting Credit Card Fraud

二分类 ROC-AUC，截止 2026-11-30。合成数据：train 699,960×26 / test 299,984×25，欺诈率 1.67%，无缺失。

## 最好成绩

| 指标 | 值 |
|---|---|
| 公共 LB | **0.94696**（ref 57858424，2026-11-01 提交） |
| 本地 OOF（5-fold） | 0.946640 |
| 方案 | LightGBM + XGBoost + CatBoost 三模型，目标编码 + 欺诈特征，调优 lr=0.03，rank 加权融合（权重 0.25/0.35/0.40） |

## 进展轨迹

| 版本 | OOF | 公共 LB |
|---|---|---|
| LGBM 基线 | 0.943692 | 0.94601 |
| + 目标编码/欺诈特征 | 0.944099 | — |
| 三模型集成 | 0.946119 | 0.94669 |
| **调优 + 加权融合** | **0.946640** | **0.94696** |

## 死路（已实测，勿重试）

- **RealMLP / NN**：合成 tabular 上 NN < GBDT（S6E10 复盘结论，S6E11 复现一致）。RealMLP 默认 256 epoch × 5 fold ≈ 7h，且中途崩（与 squares-in-squares 抢 GPU）。
- **特征升级**（sklearn TargetEncoder cv=5 全列 + 分组画像残差 + 频率公式）：特征集已饱和，OOF 0.94660 反略低于 0.94664。
- **TabPFN**：模型 HF 门控，需 HF 账号 + 接受 license + token，未启用。

## 目录结构

```
data/           原始数据（train/test/sample + zip）
scripts/        所有脚本
submissions/    submission_best_0.94696.csv（当前最好提交）
submission.csv  当前最好提交（= submissions/submission_best_0.94696.csv）
logs/           运行日志
```

## 关键脚本

| 脚本 | 作用 |
|---|---|
| `final_ensemble.py` | **最终方案**（调优后的三模型 + 加权融合），产出最好提交 |
| `tune_ensemble.py` | 单折超参搜索（得 lgb 63/30、xgb 7/30、cat 6/3）+ 融合权重搜索 |
| `ensemble_gbdt.py` | 初版三模型集成（无调优） |
| `fe_lgbm.py` | 手工目标编码 + 欺诈特征（单 LGBM） |
| `fe_upgrade.py` | 特征升级版（proper TE + 画像残差 + 频率，未涨） |
| `baseline_lgbm.py` | 最简 LGBM 基线 |
| `realmlp.py` / `tabpfn_probe.py` | RealMLP / TabPFN（均未跑通） |

## 复现最终方案

```bash
cd scripts && python final_ensemble.py   # 需 data/ 在上级目录（脚本读 ../data 或调整路径）
```

注：脚本按 `train.csv`/`test.csv` 相对路径读取，数据现已移到 `data/`，复现前需把路径改成 `data/train.csv`。
