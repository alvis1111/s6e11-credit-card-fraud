# 类别条件化数字键 TE 两折筛选

日期：2026-11-15  
状态：24 个模型及配对评估已全部完成，**三组均未通过门槛**；不扩展五折、不生成候选，当前公共榜最佳 0.95424 保持不变。

## 结果

配对对照的两折合并 Stacking AUC 为 0.9484248557，与既有实验一致。

| 变体 | fold 0 增量 | fold 1 增量 | 两折合并增量 | 通过 |
|---|---:|---:|---:|---|
| merchant_digit | +0.0000396457 | +0.0000037348 | +0.0000295081 | 否 |
| channel_digit | -0.0000064657 | +0.0000071931 | +0.0000022415 | 否 |
| card_digit | -0.0000167330 | -0.0000090885 | -0.0000150411 | 否 |

`merchant_digit` 两折均为正，但两折各自及合并增量都低于 +0.00005；`channel_digit` 合并接近零且首折为负；`card_digit` 两折及合并均为负。因此按预注册规则全部停止，不扩展三种子或五折、不训练生产版、不生成提交候选。完整数值见 `results/conditional_digit_screening.json`。

## 目的与固定设计

检验类别条件化的多尺度数字键目标编码能否为现有强自建流水线提供增量。三个独立变体分别为：

- `merchant_digit`：merchant_category × 36 个数值数字键；
- `channel_digit`：channel × 36 个数值数字键；
- `card_digit`：card_type × 36 个数值数字键。

每组在原 60 个 TE 键上增加 36 个条件键，模型输入由 120 列变为 156 列。原始终值、小数位特征、四叶 LightGBM 参数、外层第 0／1 折、内层四折、TE 种子 0、`smooth=20`、内部五折编码及元层 `C=1e-5` 全部冻结。

训练编码只在各内层训练分区交叉拟合，内层与外层验证映射只由该训练分区拟合；外层标签不参与编码、训练或早停。采用单 TE 种子的配对替换对照，共 3 组 × 2 外层折 × 4 内层折＝24 个模型。

## 预注册门槛

某组只有同时满足以下条件才获得扩展资格：

1. 两个外层折的 Stacking AUC 增量分别均至少 **+0.00005**；
2. 两折合并 Stacking AUC 增量至少 **+0.00005**。

未通过则不扩展三种子、不补齐五折、不训练生产版、不生成候选。第 0、1 折是重复使用的开发折，本实验属于筛选消融，不是独立确认。

## 复现

```bash
python experiments/2026-11-15_conditional_digit_te/scripts/run_conditional_digit_te.py
python experiments/2026-11-15_conditional_digit_te/scripts/evaluate.py
```

训练输出保存在 `runs/`，评估结果保存在 `results/conditional_digit_screening.json`。
