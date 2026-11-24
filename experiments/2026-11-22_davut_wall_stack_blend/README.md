# 主选 ＋ 35% DavutKursun 92 成员纯嵌套壁垒堆叠（2026-11-22，公共榜 0.95393，已升为新私榜主选）

状态：**已提交确认公共分 0.95393（ref `58705235`，较旧主选 `0.95385` 提高 +8.0e-5），与折外 +5.48e-5（5/5 折）同向同量级；已升为新私榜主选 `final_selection/submission_cv_0.95393.csv` 并同步到根目录 `submission.csv`。** 严格四折嵌套选权 +5.513e-5（5/5 折），留一折最差 +5.01e-5，候选归档于 `submissions/submission_candidate_primary_davut_wall35_oof_0.952772.csv`（SHA `93f1873b…`）。

## 一、来源与为什么此前未入池

来源：`davutkursun/s6e11-the-0-9526-wall-who-still-adds-signal`（2026-11-21 23:00 UTC 发布），取其 **`stack_all`** 列（92 成员纯嵌套 5 折 L2-logistic，**零公开榜反馈**，OOF AUC **0.9526105**）。

不采用同文件的 `stack_short`：作者明确说明其 32 成员前向排序在全部五折上选过，带有样本内选择乐观。

为什么 `stack_all` 比本项目 `2026-11-20_nested_stack`（200 成员，0.9525291）高出 **+8.1e-5** 且能推动主选：
1. 纳入了此前未进入 200 成员池的强独立成员：`davutkursun/s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep`（TPU 跑的 GPT-2 "Storyteller"，5 折、`K_OOF=32 / K_TEST=16`，OOF 0.950208，与主选秩相关 0.9676，在 Davut 92 池中 LOO 损失 +5.70 点）与 `davut_log::realmlp`（OOF 0.950181，LOO 损失 +5.82 点、5/5 折）；
2. 92 成员经 `ρ > 0.9999` 去重，避免了 100+ 共线弱列稀释 L2 权重。

## 二、上游源码与测试一致性审计（`scripts/audit_upstream.py`）

- **测试输出一致性**：`davut_wall/submission.csv` 与 `davut_wall/test_wall_stack.csv :: stack_all` **逐元素完全一致**（`max_abs_diff = 0.0`），299,984 行 ID 与 `sample_submission.csv` 逐行对齐。
- **折向量对齐**：`oof_wall_stack.csv` 的 699,960 行 ID 与 `fold` 列和项目 `StratifiedKFold(5, shuffle=True, random_state=42)` **逐行 100% 一致**。
- **`lm_gpt2_seed2027` 源码审计**（`data/sources/s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep.ipynb`）：固定 8 epoch，无早停，验证折标签不参与训练或选轮。
- **`davut_log::realmlp` 源码审计**（`data/sources/s6e11-what-worked-what-didn-t-lb-0-9526.ipynb`）：作者明确将 PyTabKit 默认验证早停改为 `stop_epoch=2`（不使用验证折挑轮数），`TargetEncoder(cv=5)` 严格在每折训练集内拟合；但两处细节需透明记录：① `model.fit(X_tr, y_tr, X_va, y_va)` 仍向库接口传入了验证折；② 数值分箱与整数/小数类别编码（`mlp_features`，无标签）在全训练集特征上拟合。

## 三、预注册验证结果（`scripts/run_blend.py`）

公式：`L(x) = logit(clip((rank(x) − 0.5) / n, 1e-7, 1 − 1e-7))`，候选组合 `(1 − α)·L(primary) + α·L(stack_all)`。

| 检验口径 | OOF AUC | 相对主选 Δ | 逐折 Δ (单位 1e-5) | 改善折 |
|---|---:|---:|---|---:|
| 现主选 `58507753`（全局 / fold-rank） | 0.9527176 / 0.9527124 | — | — | — |
| `davut_wall::stack_all` 单独 | 0.9526105 | −1.070e-4 | −5.50 / −16.68 / −1.99 / −4.51 / −22.27 | 0/5 |
| **四折嵌套选 α**（选出 `[0.35, 0.40, 0.35, 0.35, 0.40]`） | **0.9527676**（fold-rank） | **+5.513e-5** | `+6.90 / +4.88 / +7.48 / +7.49 / +0.82` | **5/5** |
| **生产固定 α = 0.35（全局合并）** | **0.9527724** | **+5.481e-5** | `+6.90 / +5.15 / +7.48 / +7.49 / +1.55` | **5/5** |
| 生产固定 α = 0.35（fold-rank 合并） | 0.9527696 | +5.712e-5 | 同上 | **5/5** |
| 留一折范围（删任一折后其余 4 折合并） | — | **+5.011e-5 … +6.449e-5** | 删最强折仍过 `+5e-5` 门槛 | — |
| 全量行配对 Bootstrap 95% 区间（200 次） | — | **[+3.67e-6, +1.124e-4]** | 严格大于 0 | — |

仅作参考（未捆绑进候选 CSV，保持单因素干净检验）：在 `0.65/0.35` 上再叠加 `Z1 (merchant_risk_score < 13.1)` 置底，OOF 进一步升至 **0.9527975**（额外 `+2.52e-5`，总计 `+8.00e-5`）。

## 四、测试候选校验

| 项 | 值 |
|---|---|
| 候选文件 | `submissions/submission_candidate_primary_davut_wall35_oof_0.952772.csv` |
| SHA-256 | `93f1873b029ec73b3fc1f9b2c9810c4aa96c9ef22f5a962d9798588de0b06f8d` |
| 字节 / 行数 | 7,880,557 / 299,984（ID 与 `sample_submission.csv` 逐行一致） |
| 取值范围 | `[1.571e-5, 0.999996]`，0 NaN |
| 与现主选 test Spearman | 0.998891 |
| 与 `davut stack_all` test Spearman | 0.996104 |
| 与公共备选 `0.95536` test Spearman | 0.985062 |

## 五、限制与提交预期

- **公共榜可能低于或持平 0.95385，不构成私榜变差的反证**：现主选基于 `K1`（上游 `ref7` 含公共榜反馈权重），而 `stack_all` 为 100% 零公开榜反馈的纯嵌套堆叠；混入 35% 纯嵌套栈会提高 70 万行 OOF 并稀释公共过拟合，但公共榜显示分可能因稀释 `ref7` 公共分量而略低或持平。
- 社区五折已被反复使用；配对 bootstrap 区间未计入多轮实验的选择效应；`stack_all` 的测试列按全部 70 万行重拟合元层（OOF 为五折嵌套）。
- 本轮未自动替换 `final_selection/` 或根目录 `submission.csv`，待用户决定是否提交核验后再更新。

## 六、产物

| 文件 | 内容 |
|---|---|
| `data/davut_wall/` | `oof_wall_stack.csv`、`test_wall_stack.csv`、`submission.csv`、`members.csv`、kernel 日志 |
| `data/sources/` | 三个上游原始 `.ipynb`（wall stack、experiment log、GPT-2 Storyteller TPU） |
| `scripts/audit_upstream.py`、`scripts/run_blend.py` | 上游源码/哈希审计脚本与嵌套门控+候选生成脚本 |
| `results/upstream_audit.json`、`results/blend_report.json` | 全部哈希与逐折指标 |
| `results/submission_candidate_primary_davut_wall35_oof_0.952772.csv` | 候选提交（与 `submissions/` 副本字节一致） |
| `logs/upstream_audit.log`、`logs/run_blend.log` | 运行日志 |
