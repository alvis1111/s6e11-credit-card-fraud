# 多尺度数字键目标编码＋编码种子袋化

## 目的

在当前公共榜 0.94916 配方之外新增一个互补 LightGBM 成员，检验公开高分方案中的两类方法能否迁移到本项目：多尺度数字键目标编码（TE）与内层编码种子袋化。当前最佳提交不在筛选阶段修改。

## 固定协议

- 外层：`StratifiedKFold(5, shuffle=True, random_state=314159)`，先只跑第 0、1 折。
- 基模型内层：沿用第二套 CV 的 `StratifiedKFold(4, shuffle=True, random_state=2026)`。
- 原始输入：当前第二套 CV 的 60 列，即 24 个原始字段＋36 个 CSV 真实小数位字段。
- TE 键：24 个原始字段的逐值键；六个浮点字段各增加 cents、`int(10x)`、`int(x)`、`int(x/10)`、首位数字、前两位数字，共 36 个数字键。合计 60 个 TE 特征、120 个模型输入。
- 六个浮点字段：`amount_usd`、`hours_since_last_txn`、`distance_from_home_km`、`account_balance_usd`、`velocity_score`、`merchant_risk_score`。
- 编码器：`sklearn.preprocessing.TargetEncoder(target_type="binary", smooth=20, cv=5, shuffle=True)`。
- 编码种子：0、137、271。每个内层基模型训练折分别做五折交叉拟合 TE；内层验证和外层验证只使用整个内层训练折拟合的映射。外层标签不进入编码、训练或早停。
- 模型：4 叶 LightGBM，其他参数与当前第二套 CV 小数位模型一致。模型种子固定 42，只有 TE 内层划分种子改变。
- 新成员：三个编码种子的概率平均，作为第七个 logit 特征加入现有六特征 Stacking；元层仍为 `StandardScaler + LogisticRegression(C=1e-5)`。
- 对照：当前第一、二套 CV 使用小数位、第三套使用原特征的完全嵌套 Stacking。

## 预设筛选

在两个外层折上同时评估单编码种子与三种子平均。只有新七特征 Stacking 在两个外层折均改善，且两折合并 AUC 增量至少 +0.00005，才考虑补齐其余三折。第 0、1 折此前已用于开发，筛选结果不是独立验证；若扩展，第 2–4 折单独报告。

筛选阶段不生成生产提交、不覆盖 `submission.csv` 或 `submission_best_0.94916.csv`。

## 五折嵌套结果

- 对照 Stacking：合并 AUC **0.9487329689**。
- 新七特征 Stacking：合并 AUC **0.9493677578**。
- 增量：**+0.0006347888**，5/5 折改善。
- 逐折增量：**+0.0006018842、+0.0006289309、+0.0006854754、+0.0005734770、+0.0006880699**。
- 新成员单编码种子 AUC：**0.9504129227**；三种子袋化 AUC：**0.9504832612**，袋化增量 **+0.0000703385**。
- 第 0、1 折用于筛选，第 2–4 折后续补齐；不能将五折结果称为完全未触碰的独立确认。

完整指标：`results/digit_te_stacking_increment.json`。

## 生产候选

生产五折、每折三个编码种子的 15 个模型已全部完成。新七特征生产 Stacking 的探索性元层 OOF 为 **0.9497854186**，同口径当前配方为 **0.9490976409**，增量 **+0.0006877777**，5/5 元折改善。该生产元层指标与完全嵌套指标口径不同，不应混用。

候选：`results/submission_candidate_digit_te_stacking_oof_0.949785.csv`，同步归档于项目 `submissions/`。共 299,984 行，ID 顺序与唯一性、有限概率及 `[0,1]` 范围、结果与归档字节一致性均已校验；SHA-256 为 `f91707520502f0437bfc268f92ef73a9569f18598f73e1288849555cae99accb`。

模型、预测和完整校验指标分别保存在 `results/digit_te_stacking_model.joblib`、`results/production_predictions.npz`、`results/candidate_metrics.json`。

该候选已由用户确认公共榜 **0.94989**（2026-11-03），较上一版 **0.94916** 提高 **+0.00073**。现已归档为 `submissions/submission_best_0.94989.csv` 并设为根目录 `submission.csv`；历史最佳文件均保留。
