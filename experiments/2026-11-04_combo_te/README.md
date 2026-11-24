# 四组类别交叉 TE 两折消融

## 目的与协议

在当前多尺度数字键 TE 分支中分别加入一个类别交叉键，检验其对现有强基线的增量：

- `merchant_channel`：merchant_category × channel
- `card_auth`：card_type × auth_method
- `merchant_card`：merchant_category × card_type
- `channel_device`：channel × device_type

使用外层第 0、1 折，内层划分、原始 60 列、小数位特征、原有 60 个 TE 键、LightGBM 参数和元层 `C=1e-5` 全部冻结。每组只增加一个交叉键，输入由 120 列变为 121 列。TargetEncoder 保持 `smooth=20`、内部五折和种子 0；训练编码在inner训练分区交叉拟合，验证映射只由该分区拟合，外层标签不参与。

采用单 TE 种子的配对替换对照：对照为原数字键 TE 单种子，候选为增加一个交叉键后的单种子。每组完成 2 个外层折 × 4 个内层折，共 32 个模型。预设扩展门槛为两折均改善且合并 Stacking AUC 增量至少 +0.00005。

## 结果

| 交叉组 | 对照 Stacking | 候选 Stacking | 合并增量 | 改善折数 | 通过 |
|---|---:|---:|---:|---:|---|
| merchant_channel | 0.9484248557 | 0.9484271074 | +0.0000022516 | 2/2 | 否 |
| card_auth | 0.9484248557 | 0.9484314296 | +0.0000065738 | 2/2 | 否 |
| merchant_card | 0.9484248557 | 0.9484137569 | -0.0000110989 | 0/2 | 否 |
| channel_device | 0.9484248557 | 0.9484178064 | -0.0000070493 | 0/2 | 否 |

`merchant_channel` 和 `card_auth` 虽然两折均为正，但增益远低于预设门槛；`merchant_card` 和 `channel_device` 两折均下降。四组均不扩展三种子、不补齐五折、不训练生产版、不生成候选。

第 0、1 折为重复使用的开发折，本结果只属于筛选消融，不是独立确认。完整逐折指标位于 `results/combo_screening.json`，逐折预测位于 `results/`，训练输出位于 `runs/`。

当前公共榜 **0.95166** 最佳及根目录 `submission.csv` 未修改。
