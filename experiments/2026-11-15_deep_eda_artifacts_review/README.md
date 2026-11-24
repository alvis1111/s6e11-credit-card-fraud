# Deep EDA & Artifacts 公开方案核查

日期：2026-11-15  
状态：公开笔记本和余额指纹审计已完成；交易画像首个外层折未达到预注册门槛，已停止剩余训练，不生成候选，当前公共榜最佳 0.95424 保持不变。

## 公开方案与核查范围

核查 `evgendvorkin/s6e11-deep-eda-artifacts-xgb-oof-0-950285`。作者报告单 XGBoost 五折 OOF AUC 0.95028485、公共榜 0.95101；四模型 rank 融合最高公共榜 0.95152。两者均低于当前公共榜最佳 0.95424，因此本轮只寻找可补充现有模型的新信号，不直接复跑或提交该方案。

最终单 XGBoost 的主要新增特征族是 transaction profiles：对金额、商户风险、速度、24 小时交易数、离家距离和距上次交易时间，计算类别组内均值及偏差。作者两折比较为 0.950228 对 0.950063，五折精确值 TE 加画像为 0.95028485，比此前最佳高 0.000102。其余主要提升来自我们已经测试过的整数、小数及精确值 TE。

## 余额指纹本地审计

使用比赛 699,960 行训练数据、299,984 行测试数据和原始 20,000 行数据复算：

- 原始数据中 19,260 个余额只出现一次；任意原始余额在 train/test 的精确匹配覆盖率为 84.8326%／84.8785%，唯一余额匹配覆盖率为 74.1278%／74.0573%。
- 在唯一余额匹配行中，原始标签 0／1 对应的比赛欺诈率为 1.66482%／2.08918%，但单独以原始标签预测比赛标签的 AUC 仅 0.50234775。
- 前半／后半训练的标签回声 AUC 分别为 0.50400208／0.50068391，稳定性弱。
- 移位负对照的 AUC 分别为：+0.01 美元 0.50031215、+0.02 美元 0.50346772、+0.10 美元 0.49774451、+1 美元 0.49993931。其中 +0.02 美元对照反而高于精确匹配。
- 因效应很小、半段不稳定且负对照未支持特异性，不把余额标签特征送入模型。该审计不是 OOF 模型增益估计。

完整结果见 `results/balance_echo_audit.json`、`results/balance_echo_controls.csv` 和 `results/balance_echo_halves.csv`。

## 固定的交易画像筛选设计

项目早期曾在旧基线中测试过分组画像残差，当时完整特征集未取得增益；旧实现只覆盖 merchant_category、card_type 两个单组的标准化残差，且不含本轮的距上次交易时间、组均值和组合组。本轮不是宣称画像从未出现，而是检验公开方案的画像表示能否补充后来形成的强数字键 TE 浅树及嵌套 Stacking。两者基线和特征组合不同，本轮仍以配对结果为准。

公开笔记本给出了画像特征族描述和汇总指标，但没有给出最终模型的完整训练实现及“selected combinations”的具体清单。因此以下是按文字描述固定的本地实现，不是作者模型的逐行复现；作者分数只作为研究方向证据，不与本地 OOF 直接比较。

只测试一个固定特征版本，不根据结果继续调组或调参：

- 6 个数值列：amount_usd、merchant_risk_score、velocity_score、txn_count_last_24h、distance_from_home_km、hours_since_last_txn。
- 5 个单组：merchant_category、channel、device_type、auth_method、card_type。
- 3 个预指定组合：merchant_category×channel、merchant_category×auth_method、channel×device_type。
- 每组每列加入组均值和当前值减组均值，共 8×6×2＝96 列。统计只使用输入特征，不使用标签；为与最终推理口径一致，均值由 train＋test 合并数据计算。
- 对照为现有 120 列，候选为 216 列；原始特征、小数位、60 个 TE 键、smooth=20、四叶 LightGBM、外层第 0／1 折、内层四折、TE 种子 0 和元层 C=1e-5 均保持不变。原计划 8 个模型；首个外层折失败后按规则停止，实际完成 4 个模型。

## 预注册门槛

只有两个外层折的 Stacking AUC 增量分别均至少 **+0.00005**，且两折合并增量也至少 **+0.00005**，才获得扩展资格。未通过则不补齐五折、不生成候选，也不继续调整画像分组。第 0、1 折为重复使用的开发折，本结果只属于筛选消融，不能视为独立确认。

## 配对结果与停止决定

| 指标 | 对照 | 交易画像候选 | 增量 |
|---|---:|---:|---:|
| fold 0 候选成员 AUC | 0.9451932188 | 0.9453718543 | +0.0001786355 |
| fold 0 最终 Stacking AUC | 0.9442601624 | 0.9442855929 | **+0.0000254305** |

画像特征提高了候选成员自身 AUC，但经过既有六成员及元层融合后，增量只剩 +0.00002543，未达到每折至少 +0.00005 的必要条件。因此不运行第二个外层折、不补齐五折、不生成生产模型或提交候选，也不继续扫描画像分组。完整数值见 `results/transaction_profiles_screening.json`，其中 `outer_folds=[0]` 明确记录了提前停止范围。

这一结果只否定本次固定画像表示在当前强 TE 融合中的扩展资格，不否定作者方案在其自身 XGBoost 中的报告增益，也不证明所有画像构造都无效。

## 复现

```bash
python experiments/2026-11-15_deep_eda_artifacts_review/scripts/audit_balance_echo.py
"C:/Users/GEM07/AppData/Local/Programs/Python/Python313/python.exe" experiments/2026-11-15_deep_eda_artifacts_review/scripts/run_transaction_profiles.py --outer-folds 0
"C:/Users/GEM07/AppData/Local/Programs/Python/Python313/python.exe" experiments/2026-11-15_deep_eda_artifacts_review/scripts/evaluate_transaction_profiles.py --outer-folds 0
```

训练支持断点续跑。当前公共榜最佳 0.95424 及根目录 `submission.csv` 均未修改。
