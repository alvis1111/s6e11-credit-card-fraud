# step E 折外重建：公共 +1.02e-3 在本地验证里是否保留（2026-11-18 晚）

状态：**已重建，答案是否定的：同一批行、同一套折上，step E 的折外 AUC 比主选低 7.79e-4，0/5 折改善。** 主选与备选不变，未生成任何提交文件。

## 一、问题

最终两份候选：主选 `submission_cv_0.95385.csv`（K1＋0.15×(v5−v28)，OOF 0.9527175532），备选 `submission_public_0.95487.csv`（pjw step E）。公共榜上 step E 高 0.00102。此前 step E 的折外只有作者报告的 "+6.7、4/5"，本仓库没有复算过——缺的是 RealMLP PyTabKit **v15** 的逐行 OOF（我们归档的 v5 是更早版本，AUC 0.949977；v15 是 0.950314）。

本轮把这块补上：作者 kernel 的 OOF 段是公开代码，输入全部钉了 SHA-256，可以直接重建。

## 二、输入与校验

| 输入 | 状态 |
|---|---|
| `rank1_q17_streams.npz`（y_train、folds、16 个公开流） | SHA `0fe4ab12…` 一致 |
| 70 成员 OOF bank（140 个 npy） | 摘要 `ddd0b8e8…` 一致 |
| `wide_lm_stack_nested.npy` / `_test.npy` | SHA `69375871…` / `b37471e6…` 一致 |
| TabM OOF / test（busyaprime） | SHA `aa0f917f…` / `bb8be804…` 一致 |
| 5 个钉住的公开 CSV（goodpjw v9、BhuvanNR step10、yekenot v15/v28、alexchilton v23） | 五个 SHA 全部一致 |
| **yekenot PyTabKit v15 的 OOF** | 本轮取得：`kaggle kernels output yekenot/ps-s6-e11-realmlp-pytabkit`，AUC **0.950314**，与作者 kernel 日志逐位一致；文件 SHA `4fe262f0…` |
| 折向量 | 与项目 `StratifiedKFold(5, shuffle=True, random_state=42)` **逐行相同（一致率 1.0）** |

## 三、重建校验（先证明代码对，再读结论）

按作者 kernel 的 OOF 段逐行移植后，他打印的九个数全部复现（单位 1e-5，"折改善"数与作者一致）：

| 步骤 | 本仓库 | 作者 | 折改善 |
|---|---:|---:|---:|
| step B | +2.96 | +3.0 | 4/5 |
| step A | +9.94 | +9.9 | 5/5 |
| 1.5× step B | +2.78 | +2.8 | 4/5 |
| step C | +10.65 | +10.7 | 5/5 |
| v19 | −9.45 | −9.4 | 1/5 |
| step D | +16.47 | +16.5 | 5/5 |
| v20 | +11.46 | +11.5 | 4/5 |
| **step E** | **+6.72** | **+6.7** | **4/5** |
| step F | −8.18 | −8.2 | 0/5 |

三个无 OOF 的输入按作者的方式做测试侧线性回放，R² 也与他打印的一致：stack 0.99875、base_ours 0.98760、base_bhuv 0.98728。

## 四、结果：公共优势在折外不保留，方向反转

| 向量 | OOF AUC（700,000 行，同折） |
|---|---:|
| 0.95442 起点（TOP_O，回放基座） | 0.9518512534 |
| step C | 0.9519855909 |
| step D | 0.9519214637 |
| step E | **0.9519385457** |
| K1 | 0.9526642487 |
| **主选（K1＋0.15×(v5−v28)）** | **0.9527175532** |

| 比较 | Δ | 逐折 | 折改善 | Spearman |
|---|---:|---|---:|---:|
| step E vs 主选 | **−7.7901e-4** | −1.021e-3 / −1.114e-3 / −3.60e-4 / −7.46e-4 / −5.55e-4 | **0/5** | 0.9931 |
| step E vs K1 | −7.2570e-4 | −9.96e-4 / −1.082e-3 / −2.40e-4 / −7.30e-4 / −4.62e-4 | **0/5** | 0.9916 |

公共榜上 step E 高 **+1.02e-3**；折外它低 **7.79e-4**，且五折全负。整条公共链的起点（0.95442 文件）折外就已经比 K1 低 8.1e-4——公共 0.954–0.955 的这几个台阶，测的是 60,000 行公共切片的拟合，不是 700,000 行的排序能力。

## 五、这个结论的强度与限制

- **方向稳健**：step E 的折外是**样本内**的（台阶权重见过全部五折），这一点系统性地**有利于** step E；即便如此它仍低 7.8e-4，且 0/5 折。回放误差影响的是幅度，不足以翻转方向。
- **幅度是近似**：三个输入（两个基座文件与 alex 的 stack）没有 OOF，按测试侧线性回放，R² 0.987–0.999；它们构成 0.95442 起点，所以绝对水平会带一点回放偏差。作者本人也把这一段标为 "in-sample, replay"。
- **与作者建议一致**：该作者在 kernel 的 Limits 里写，"For the private rows, a CV-backed file such as the `submission_cv.csv` of our LM Ladder notebook (OOF 0.95266) is the safer pick"——那句话指的就是我们主选所依赖的 K1 线。
- **不覆盖**：step E 文件本身在公共榜的 0.95487 是实测；本结论只说明它的折外证据不支持私榜，不说明它公共分有误。

## 六、决定

- 主选保持 `final_selection/submission_cv_0.95385.csv`，备选保持 `submission_public_0.95487.csv`；两份都已提交过，无需新提交。
- 公共/私榜取舍现在有了两侧证据：公共 step E +1.02e-3，折外 step E −7.79e-4（0/5）。这与"按私榜优先"的既定目标一致。

## 七、产物

| 文件 | 内容 |
|---|---|
| `scripts/reproduce_step_e_oof.py` | 全链重建 + 九个作者数字断言 + 与主选比较 |
| `results/chain.json` | 输入哈希、校验、链条水平、比较 |
| `results/step_e_oof.npy`、`results/v20_oof.npy` | 700,000 行的 step E / v20 折外向量 |
| `data/rmlp_pytabkit/oof_preds.csv`、`submission.csv`、`*.log` | yekenot PyTabKit 当前版本输出（OOF AUC 0.950314；其 submission 的 SHA `b1462d0c…` 与作者钉住的 v15 完全相同，说明取到的就是同一版） |
| `data/inputs.json` | 三个下载文件的来源、时间、字节数与 SHA-256；钉住输入的哈希在 `results/chain.json` |
| `logs/reproduce.log` | 运行日志 |

```bash
cd C:/Users/GEM07/OneDrive/Desktop/s6e11-credit-card-fraud
python experiments/2026-11-18_step_e_oof/scripts/reproduce_step_e_oof.py
```
