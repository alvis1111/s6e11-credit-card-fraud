# 2026-11-01 — 公共榜 0.94762

成绩由用户回报；OOF AUC 0.947196。完整方法与限制见 [实验报告](experiment_report.md)。

- `scripts/`：训练、评估、特征处理与依赖版本。
- `runs/`：26 次已完成训练的模型、逐折验证/测试预测、参数和 fold ID。
- `results/`：五折指标、OOF 与测试预测、提交校验及修正编码后的对照提交。
- `logs/`：筛选、五折训练与校验日志。
- `selection.json`：首折筛选后固定的候选配方。
- `submission_record.json`：公共榜分数来源、融合权重与提交文件 SHA-256。
- `provenance/README_before_0.94762.md`：整理前的项目说明备份。

当前最佳 CSV 在项目根目录 `submissions/submission_best_0.94762.csv`，与根目录 `submission.csv` 内容相同。原始数据继续位于项目根目录 `data/`。无需再次解压旧复现包。
