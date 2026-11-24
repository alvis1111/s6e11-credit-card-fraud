# Kaggle Playground S6E11 — Predicting Credit Card Fraud

[比赛页面](https://www.kaggle.com/competitions/playground-series-s6e11)。二分类 ROC-AUC。数据：train 699,960×26 / test 299,984×25，正例 11,689（约 1.67%），无缺失。原记录截止日期为 2026-11-30。

## 当前最好成绩

| 指标 | 值 |
|---|---|
| 公共榜 | **0.94866**（2026-11-02 用户回报；提交编号未提供） |
| 相对上一版公共榜 | **+0.00073**（上一版 0.94793） |
| 五折 OOF AUC | **0.948475204** |
| 当前提交 | `submission.csv` = `submissions/submission_best_0.94866.csv` |
| 配方 | 35% XGBoost depth-2 / max_bin=4096 + 35% LightGBM leaves=4 / max_bin=2047 + 30% EBM（2 袋、2,500 轮、10 交互） |

代码、模型及预测位于 `experiments/2026-11-02_high_bin_ebm/`。公共榜回报对应原候选 `submission_candidate_oof_0.948475.csv`；五折 OOF 与公共榜分数分别记录。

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
| **高分箱双模型 + EBM** | **0.948475** | **0.94866** |

## 目录

```text
data/                                  原始数据
scripts/                               历史脚本
logs/                                  历史运行日志
submissions/
  submission_best_0.94696.csv           历史最佳，保留
  submission_best_0.94762.csv           历史最佳，保留
  submission_best_0.94792.csv           上一版最佳，保留
  submission_best_0.94793.csv           历史最佳
  submission_best_0.94866.csv           当前公共榜最佳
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

## 复现历史 0.94793 版本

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

## 新一轮候选（未提交）

实验目录：`experiments/2026-11-01_bins_and_small_trees/`。

固定候选五折 OOF **0.948127**，较当前 0.94793 版本的 OOF **0.947735** 提高 **+0.000392**，5/5 折改善。候选是否通过出文件条件：`True`。公共榜分数未知。

当时的待提交文件：`submissions/submission_candidate_round3.csv`。该轮为历史候选，公共榜 0.94793 的最佳归档仍保留。新方案详情、代码、模型及预测均在该实验目录内。

## 高分箱与 EBM 方案（公共榜 0.94866）

实验目录：`experiments/2026-11-02_high_bin_ebm/`。

- 纯 `xgb_full + lgb4` 双模型平均：五折 OOF **0.948164**。
- `xgb_bin4096 + lgb2047` 高分箱双模型平均：五折 OOF **0.948314**。
- 固定最终配方：70% 高分箱双模型 + 30% EBM（10 交互、有限预算），五折 OOF **0.948475**，较高分箱双模型提高 **0.000161**，四折改善。

最终候选：`submissions/submission_candidate_oof_0.948475.csv`。文件已核验 299,984 行、ID 顺序与唯一性、概率范围和 SHA-256。该候选已由用户确认公共榜 **0.94866**，现已设为根目录 `submission.csv`。原 0.94793 最佳文件仍保留。
