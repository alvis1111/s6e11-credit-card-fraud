# S6E11：最新公开方案与下一轮提分建议

核查日期：2026-11-03（Asia/Shanghai）。本次读取最新本地结果、检索并检查公开代码、分析已有嵌套预测；没有启动新训练，也没有改动桌面项目和提交文件。

## 结论

下一轮优先做 **数值小数位／取值频次特征 + 浅层 LightGBM**，再考虑同一特征上的 depth-3 CatBoost。保留公共榜 0.94885 的现有 Stacking。当前不优先扩大 TabM、EBM 袋数或原始数据联合训练。

这次找到新的公开实现，提供了此前模型之外的特征方向；其自报成绩值得调查，但还不是可直接复用的可靠收益。

## 当前状态已经变化

- README 当前最佳公共榜为 **0.94885**，属于用户回报记录。
- GPU TabM（学习率 0.0005）已完成：首折单模型 0.946981980，加入 10%／20% 后分别下降 0.000256941／0.000521008。这条配置已完成受控复核，不再建议重复。
- 完全嵌套五折已完成：Stacking 0.948603847，两轮概率融合 0.948561193，差值 **+0.000042654**，4/5 折改善；相对三轮概率融合 5/5 折改善。支持继续保留 Stacking。
- 不能将嵌套 AUC 与原先元层 OOF 0.948941375 直接相减判断退步：训练规模和预测方式不同。嵌套训练阻断了本轮外层标签进入拟合，但不能消除此前使用全体数据开发和选配置的历史影响。
- `notes/decision.md` 仍停留在 GPU TabM 复核之前，其下一步建议已经过时；本次以最新 README 和结果 JSON 为准。

## 公开方案核查

### 1. oivler/kaggle-credit-card-fraud：最高优先级

[原始 Notebook](https://github.com/oivler/kaggle-credit-card-fraud/blob/main/model.ipynb)。本次直接下载公开仓库快照并读取代码与保留输出，未执行其代码。

| 项目 | 仓库内证据 |
|---|---|
| 标题 | `Score: .95076`，未说明可核验的提交编号／版本；本次未核实到官方榜单 |
| LightGBM 三叶模型 | Notebook 输出 OOF 0.949261 |
| CatBoost depth=3 | Notebook 输出 OOF 0.948655 |
| 最终 Hill-climbing 融合 | Notebook 输出 OOF 0.949361299 |
| 原始数据联合训练 | 代码支持，但此次保留输出为 **has_original=False** |
| 特征数 | 保留输出为 179 |

可借鉴内容：

- 对 amount、交易间隔、距离、余额、velocity_score、merchant_risk_score 六列提取整数部分、小数部分、十进制数字、舍入值和取值频次。
- 浅树仍是主力：主 LightGBM 为 `num_leaves=3, max_depth=2, learning_rate=0.015, min_child_samples=20`，最多 10,000 轮、早停 300；另有 4／7 叶模型。
- depth-3 CatBoost 在该特征集上能参与融合。此前其他 CatBoost 配置的失败不能直接否定这个组合。

需要修正的地方：

1. **目标编码必须放进每个模型验证折的训练部分。** 原实现先在整个训练集生成五折 OOF 编码，再在这张表上训练五折模型。虽然验证行自身的编码没有直接使用该行标签，但其他训练行的编码可以包含当前验证折的标签，存在间接泄漏路径。不能把这个 OOF 数字当成已复现的无泄漏成绩。若启用原始数据分支，其编码还使用了全体比赛训练标签；保留输出显示这次未启用该分支。
2. **Hill-climbing 的权重在整份 OOF 上选择、再报告同一份 OOF 分数。** 这是用于选择的指标，仍需外层评估。
3. **浮点提位不等于 CSV 的实际小数位。** 原代码为 `((vals * 10**k) % 10).astype(int)`，并提取到第七位。对本地训练集，金额列百分位与直接从 CSV 提取的数字有 **5.6303%** 不一致；六列第二位的不一致比例约 5.6%–8.0%。这些特征可能混合了数值内容与浮点计算产物，必须分别验证，不能将高位残差直接解释成真实金额精度。

我的判断：**优先迁移无标签的小数位和频次特征；目标编码与原融合代码都应重写验证流程。** 标题的 0.95076 只是待核实线索，不是我们下一版的分数承诺。该运行未使用原始数据，也不能用它支持继续加原始样本。

### 2. bilalmustaqeem786/kaggle-competition-solutions：作为消融参考

[README](https://github.com/bilalmustaqeem786/kaggle-competition-solutions/blob/main/README.md)；[Notebook](https://github.com/bilalmustaqeem786/kaggle-competition-solutions/blob/main/s6e11-fraud-solution-v2.ipynb)。

作者记录 v1 榜分 0.94650、v2 0.94638，未在官方榜单独立核验。v2 加入周期时间、类别频次、金额比例和交互，再用 LGB／XGB 多种子及 CatBoost 集成。代码里 OOF 使用排名融合，而最终提交使用概率平均，二者并非同一配方。

我的判断：没有显示优于当前方案的证据，可用来查漏已有特征；不值得完整重跑其深树、多种子配置。

### 3. dailycodepython/Kaggle-Credit-Card-Fraud-Information-Theory：低优先级

[README](https://github.com/dailycodepython/Kaggle-Credit-Card-Fraud-Information-Theory/blob/main/README.md)；[Notebook](https://github.com/dailycodepython/Kaggle-Credit-Card-Fraud-Information-Theory/blob/main/Kaggle_S6E11_shannon_entropy_non_linear_scaled_triple_stack.ipynb)。

实际保留输出：等权 OOF 0.946233，调权后 0.946310。主要为金额压缩、时间函数、逐行分箱熵、少量交互及三模型融合。没有与去掉这些特征后的同配置对照；权重仍在同一份 OOF 上选择。

我的判断：物理类比和“消除过拟合”的表述没有得到代码实验的充分支持。至多拆一个特征做消融，当前不优先复现整套。

### 其他检索结果

- [CJRockball/kaggle_s6e11](https://github.com/CJRockball/kaggle_s6e11)：以通用 ML 工程框架为主，`validation.md` 为 project in progress，未找到可用的本赛题强成绩记录。
- [abdallahh07/credit-card-fraud](https://github.com/abdallahh07/credit-card-fraud)：当前快照主要为 EDA 和空训练模块，尚无足够模型证据。
- 前次已检查的 mrjohnsonsea、akkvjoe 方案仍可作基线资料；本轮优先级低于新发现的 oivler 特征方向。

检索范围说明：GitHub 公开仓库关键词检索返回 9 个 `s6e11` 仓库，其中一个为无关硬件项目。Kaggle Code／Discussion 页面未能返回可读取的完整列表，因此这不是所有公开 Notebook 的完整盘点。GitHub 连接器不可用，后续经网络授权直接查询公开 API、下载仓库快照。API 随后触发共享限流，源码改由公开 codeload 获取；没有使用登录凭据。快照 SHA-256 记录在各来源 `manifest.json`。

## 建议的执行顺序

### 第一轮：无标签特征消融

固定现有浅层 LightGBM 配置及验证划分，分别比较：

1. 原始 24 列对照。
2. 原始列 + 六个数值列的真实小数位、整数／小数部分、整值标志。
3. 原始列 + 六个数值列的精确取值频次及少量舍入值频次。
4. 仅在前两类单独显示价值后测试组合。

原数值列始终保留。提位从 CSV 文本或可靠整数化得到；本地训练／测试主体是一至两位小数，但有极少数额外精度值，不应直接截断原值。频次映射在训练侧拟合，验证／测试未知值用预定回退。第一轮不引入 TE，也不混入原始数据，从而判断特征本身是否有用。

对有价值的特征集，再单独试公开方案的三叶、低学习率参数块；同时保留相同参数的原特征对照，避免混淆“参数收益”和“特征收益”。

### 第二轮：新增模型是否改善当前融合

如果新的 LightGBM 有信号，再试同一特征上的 depth-3 CatBoost。评价目标是加入当前 Stacking 后的增量，而非只看新模型单独 AUC；相关度低本身也不够。

若需要 TE：每个外层训练集内部再交叉生成训练编码；外层验证只使用外层训练数据拟合出的映射。早停、选特征及融合权重同样留在训练侧。可参考 [scikit-learn TargetEncoder 的交叉拟合说明](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html)。

### 第三轮：复折与提交门槛

- 先做两个同划分、同训练规模的外层折对照；基线使用已有嵌套预测，候选的训练/预测方式必须匹配。
- 可以把融合 AUC 约 **+0.00005** 作为继续投入的操作门槛；这不是统计显著性的定义，也不是收益预测。
- 选定配置后固定特征、参数、权重，完成其余折；检查整体增量、逐折方向和主要样本群的变化。筛选阶段看过的折如实标记为已用于选择。
- 再生成独立候选并提交验证。0.94885 最佳归档保持，公共榜结果另行记录。

## 现有预测的补充诊断

已重新合并 699,960 行嵌套外层预测，复算 AUC 与报告一致。按每个正例被负例排在前面的比例分解 AUC 误排：最难的 500 个正例贡献约 **37.95%** 的总误排，最难的 1,000 个约 **57.06%**。这适合用于检查模型之间是否有互补错误，不能据此认定这些标签有误或将其删除。

逐字段精度、取值数、浮点提位差异和分组误排统计见 `local_diagnosis.json`。这些都是描述性结果，尚未证明新特征可以提高分数。

本次未生成新提交。下一步最明确的实验是：**现有浅层 LightGBM 上，分别加入真实小数位与取值频次，先做对照，再决定是否扩展。**
