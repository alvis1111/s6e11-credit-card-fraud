# Kaggle Playground S6E11 — Predicting Credit Card Fraud

[比赛页面](https://www.kaggle.com/competitions/playground-series-s6e11)。二分类 ROC-AUC。数据：train 699,960×26 / test 299,984×25，正例 11,689（约 1.67%），无缺失。原记录截止日期为 2026-11-30。

## 当前最好成绩

| 指标 | 值 |
|---|---|
| 公共榜 | **0.94793**（2026-11-01 用户回报；提交编号未提供） |
| 相对上一版公共榜 | **+0.00001**（上一版 0.94792） |
| 五折 OOF AUC | **0.947735** |
| 当前提交 | `submission.csv` = `submissions/submission_best_0.94793.csv` |
| 配方 | 0.05×旧 LGBM + 0.07×旧 XGBoost + 0.08×旧 CatBoost + 0.80×depth-2 原生类别 XGBoost 三种子平均；概率融合 |

当前 XGBoost 仅使用原始 24 特征，depth=2、min_child_weight=20、lr=0.03，使用 seed 42、2026、777 的五折测试预测平均。三种子版本较单 seed 42 的固定配方提高 0.000035 OOF，四折改善、一折下降。旧模型目标编码仍保留参考流程中的限制，详见此前实验报告。

## 进展轨迹

| 版本 | OOF | 公共榜 |
|---|---:|---:|
| LGBM 基线 | 0.943692 | 0.94601 |
| 目标编码/欺诈特征 | 0.944099 | — |
| 三模型集成 | 0.946119 | 0.94669 |
| 调优 + 排名融合 | 0.946640 | 0.94696 |
| 浅层类别 XGBoost + 概率融合 | 0.947196 | 0.94762 |
| depth-2 XGBoost + 权重复核 | 0.947699 | 0.94792 |
| **depth-2 三种子平均** | **0.947735** | **0.94793** |

## 目录

```text
data/                                  原始数据
scripts/                               历史脚本
logs/                                  历史运行日志
submissions/
  submission_best_0.94696.csv           历史最佳，保留
  submission_best_0.94762.csv           历史最佳，保留
  submission_best_0.94792.csv           上一版最佳，保留
  submission_best_0.94793.csv           当前最佳
submission.csv                         当前最佳的快捷副本
experiments/2026-11-01_lb_0.94762/
  README.md                            历史实验目录说明
  experiment_report.md                 方法、逐折分数、代码检查与限制
  submission_record.json               历史成绩与提交校验值
  scripts/                             历史可复现脚本与 requirements.txt
  runs/                                模型、逐折预测、参数、类别映射
  results/                             指标、OOF/测试预测与校验记录
  logs/                                历史运行日志
  provenance/                          整理前 README 备份
experiments/2026-11-01_final_blend/
  scripts/finalize.py                  单种子融合、提交与校验脚本
  results/validation.json              单种子候选的五折指标与文件校验
  submission_record.json               单种子公共榜成绩与提交校验值
experiments/2026-11-01_d2_seed_ensemble/
  scripts/run.py                       补跑指定种子和折
  scripts/evaluate.py                  三种子固定融合、筛选与文件校验
  runs/                                新增种子的逐折预测和参数
  results/                             三种子 OOF、测试预测与指标
  submission_record.json               当前公共榜成绩与提交校验值
```

## 复现当前最佳

当前融合依赖 `2026-11-01_lb_0.94762/runs` 和 `2026-11-01_continue/runs/experiment3.npz` 中已保存的逐折预测。从本项目根目录运行：

```powershell
python experiments/2026-11-01_d2_seed_ensemble/scripts/run.py --seed 2026 --folds 0 1 2 3 4
python experiments/2026-11-01_d2_seed_ensemble/scripts/run.py --seed 777 --folds 0 1 2 3 4
python experiments/2026-11-01_d2_seed_ensemble/scripts/evaluate.py
Copy-Item experiments/2026-11-01_d2_seed_ensemble/results/submission_candidate.csv submission.csv
```

训练脚本会复用已存在的逐折预测。评估脚本固定 80/20 配方，只有在整体 OOF 改善且至少四折改善时生成候选，并检查 ID、行数、概率范围和 SHA-256。更改参数、数据、特征或依赖时必须换用新的实验目录，避免复用旧缓存。

历史 `scripts/final_ensemble.py` 对应旧版 0.94696，不是当前最佳；它按当前工作目录读取 train/test，直接从 `scripts/` 运行仍需调整数据路径。

## 历史试验记录

以下保留此前记录的结论，不代表这些方法在所有配置下均无效：

- **RealMLP / NN**：合成 tabular 上 NN < GBDT（S6E10 复盘结论，S6E11 复现一致）。RealMLP 默认 256 epoch × 5 fold ≈ 7h，且中途崩（与 squares-in-squares 抢 GPU）。
- **特征升级**（sklearn TargetEncoder cv=5 全列 + 分组画像残差 + 频率公式）：特征集已饱和，OOF 0.94660 反略低于 0.94664。
- **TabPFN**：模型 HF 门控，需 HF 账号 + 接受 license + token，未启用。

详细原始说明已备份到 `experiments/2026-11-01_lb_0.94762/provenance/README_before_0.94762.md`。
