# 2026-11-27 公开方案复查与历史输出验证

状态：Dennis V54 与 Monya V10 均由 GEM 实测公共 0.95748；当前公共备选采用 Dennis V54，私榜主选 58705235 不变。

完整检索、排除项和血缘说明见 `report.md`。本目录保存交付归档；原始历史输入和完整工作过程保留在原工作区，不作为本目录的独立数值重跑声明。

## 实测结果

| 候选 | 公共 ROC-AUC | 处理 |
|---|---:|---|
| Rishabh V16 | 0.95727 | 已验证归档 |
| Rishabh V17 | 0.95726 | 已验证归档 |
| Rishabh V18 | 0.95740 | 已验证归档 |
| Dennis V54 | **0.95748** | **当前公共备选** |
| Monya V10 | **0.95748** | 同分备选，不重复提交 |

五份文件均为 299,984 行，ID 顺序与样本提交一致，预测值有限。均无匹配 OOF，不能据此替换有折外证据的私榜主选。Dennis 与 Monya 的 0.95748 都是用户实测确认，不再只是作者报告。

## 目录

- `results/`：五份已验证候选、分数记录、哈希与校验结果。
- `provenance/scripts/`：本轮工作脚本原样归档；其中绝对路径对应原工作区。
- `provenance/metadata/`：Dennis 与 Monya 的公开 notebook 元数据和源码。
- `provenance/submission_result.png`：Rishabh V16–V18 的提交截图；Dennis 与 Monya 的分数依据为用户消息确认。
