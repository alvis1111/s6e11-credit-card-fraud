# 公开 TabPFN-3.5 接入当前主选：五折均选 0 权重（关闭）

状态：**完整公开 OOF／test／fold_id 已核验；在当前主选 `58705235` 上没有任何一个留出折选择正权重，未通过门槛，不生成候选、不重训。**

## 为什么核查

Davut 的公开方案提供五折 TabPFN-3.5 和 TabICLv2 预测。TabPFN 单模 OOF `0.9485306796645354`，在大模型池中的最终系数仍为正；TabICLv2 系数为负，因此只预注册检验 TabPFN。

## 固定协议

1. 冻结输入 SHA-256，训练 699,960 行、测试 299,984 行。
2. 公开 `fold_id.npy` 必须与本地 `StratifiedKFold(5, shuffle=True, random_state=42)` 完全一致。
3. 精确重建主选 OOF `0.9527723622444482`（±1e-9），公开 TabPFN OOF 同样复现一致。
4. 每个留出折只用其余四折，从 `{0.00, 0.05, …, 0.60}` 选择 `(1−α)L(main)+αL(TabPFN)` 的权重。
5. 门槛：嵌套 fold-rank 增量至少 `+5e-5` 且至少 `4/5` 折改善；生产权重只取五个嵌套权重的中位数，不扫生产权重。

## 结果

| 指标 | 结果 |
|---|---:|
| 主选全局 OOF | 0.9527723622444482 |
| TabPFN 全局 OOF | 0.9485306796645354 |
| 与主选 Spearman | 0.9682280362 |
| 五折选择权重 | **[0, 0, 0, 0, 0]** |
| 嵌套 fold-rank 增量 | 0 |
| 改善折数 | 0/5 |
| 固定生产权重 | 0 |
| 是否生成候选 | **否** |

结论：弱参考池上的 TFM 增益不能外推到当前强主选。公开完整预测在当前主选上没有可选择的正权重，因此不需要再消耗本机高显存重训。

## 复现与文件

从项目根目录运行：

```bash
python experiments/2026-11-23_tfm_primary_screen/scripts/run_screen.py
```

| 路径 | 内容 |
|---|---|
| `scripts/run_screen.py` | 固定协议、输入哈希、对齐断言与检验 |
| `results/screen.json` | 全部数值与输入 SHA-256 |
| `data/source.txt` | 公开 notebook 源码 |
| `data/scoreboard.csv` | 公开模型池结果 |
| `data/davut_tfm/oof_full/` | 复测所需 TabPFN OOF、test、fold_id |
