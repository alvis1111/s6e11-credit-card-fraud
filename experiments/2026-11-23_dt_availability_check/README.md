# Digit Transformer 原版可用性核查（2026-11-23）

状态：**仍不可得**。原版 kernel 私有（403）；作者 2026-11-21 新 kernel 只输出 5 个 <1KB 的 submission CSV，没有预测数组；2026-11-20/22 新发布的数据集均为 board 输出或 test-only logits，**缺逐行 OOF 与折编号**，无法进入配对门槛。主选不变。

## 一、要拿的东西

原版 `oof_tflm_fable.npy` / `test_tflm_fable.npy`（BhuvanNR 的私有 GPU notebook `s6e11-target-first-digit-transformer`），或任何**独立模型**的三件套：训练集逐行折外预测、折编号、测试集预测。缺折编号或只有公共榜分数的文件不能做配对检验。

## 二、本次核查（2026-11-22 晚，UTC+8）

| 查询 | 结果 |
|---|---|
| `kaggle kernels files bhuvannr/s6e11-target-first-digit-transformer` | **403** `You don't have access to this resource.` |
| `kaggle kernels list -s "s6e11 digit transformer"` | 无原版公开条目；作者新 kernel 为 `bhuvannr2006/s6e11-40-scored-files-one-forecast-lb-0-95534`（11-21） |
| 上述新 kernel 的输出 | `submission.csv` (897 B)、`submission_0p95534.csv` (921 B)、`submission_private_pick.csv` (936 B)、`submission_probe1/2.csv` (918 B) —— **只有 CSV，无 `.npy`/`.npz`**，且体积不足正常 299,984 行提交的 1/8000 |
| `kaggle datasets list -s s6e11 --sort-by updated`（前 13 条） | 均为 pinned board 输入/输出包（goodpjw board、step J–R、public frontier 等） |
| `malyshevdanil/s6e11-nov22-public-frontier` 文件 | `additional_scored_rankings.npz`、**`new_member_logits.npy`（1,200,064 B ≈ 300k×float32）**、`new_member_names.json`、`provenance.json` —— 只有测试集 logits，**无 OOF、无折编号** |
| `hosen42/s6e11-e1-inputs-public` | `goodpjw_step_j…o` 六个 7.88 MB 提交 CSV，无 OOF |
| `asteriospanoras/s6e11-public-board-files` | `SHA256SUMS` + 各作者提交 CSV，无 OOF |

## 三、结论与解锁条件

- 原版仍只能靠重训（作者曾报 OOF 0.948239、与已有成员最高秩相关 0.970），或作者公开 kernel / 上传数组。
- 替身路线（`dariushafshar/s6e11-gpu-oof-members :: gx_digit_transformer`，OOF 0.944185）已在 2026-11-19 跑过，合并 **−1.34e-6、0/5**，不重复。
- 本轮之后的任何新成员，进入门槛前必须具备：699,960 行 OOF + seed-42 五折折编号 + 299,984 行测试预测，且能复现其自报逐折 AUC。仅有公共分数的文件一律先降级为"board 对冲候选"，不进入配对检验。

## 四、产物

| 文件 | 内容 |
|---|---|
| `results/availability.json` | 每条查询的原始返回摘要与判定 |
| `logs/scan.log` | 命令与原始输出（节选） |
