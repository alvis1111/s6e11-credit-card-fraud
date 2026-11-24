# 自训 GPT-2 双前缀差训练（fold 0 未通过，路线关闭）

状态：**已关闭**。fold 0 处理 − 对照 +3.59e-5，接入主选主口径 **−8.32e-5**，残差单独 AUC 0.4919；按预注册不跑 fold 1，无候选。复盘见 `reviews/2026-11-23_gpt2_dual_prefix_round.md`。

## 一、为什么是这一项

- 自训 nat1（8 epoch，NATURAL 格式）在旧融合上做过两折诚实重拟合：fold 0→1 **+6.67e-5**、fold 1→0 **+1.23e-4**，两向过门槛；但那是 71 成员 bank，不是现在的主选 `58705235`（OOF 0.9527723622）。旧结果只支持"值得在新主选上复测"，不能当作预期涨幅。
- 现有推理方式：同一笔交易分别在 `is_fraud is False` / `is_fraud is True` 两个前缀下给字段打分，取差值 `d = NLL_false − NLL_true`（再对 K 个字段顺序做 logsumexp + 先验）。**训练目标却仍是普通 next-token CE**，标签只作为文本里的一个字段。
- 本实验只改一件事：让训练**直接用这个差值预测真实标签**（BCE），使"对区分欺诈没帮助的字段"不必占据同样的权重。

## 二、假设（预注册）

在同一份起始权重、同一批交易、同一字段顺序、同一训练预算下，用 `BCE(d, y)` 继续训练的主干，其留出折 AUC 会高于继续用 CE 训练的对照；接入主选后两折均 ≥ +5e-5。

被证伪的观察：任一折处理不高于对照，或接入主选后该折增量 < +5e-5。

## 三、协议（跑之前固定）

| 项 | 固定值 |
|---|---|
| 起始权重 | `ckpt/nat1/fold_0.pt` / `fold_1.pt`（8 epoch，训练行 = 其余四折），**两臂完全相同**，只取 `model`（丢弃优化器状态） |
| 数据 | `cache_nat.npz`（NATURAL 格式，1,372 词表 + 24 列 token）；训练行 = 该折其余四折的 559,968 行 |
| 预算 | **1 epoch = 17,499 step**，batch 32，AdamW lr **5e-5**、cosine 到 0、warmup 100 step；两臂 step 数、batch 顺序（同 seed）、dropout 完全相同 |
| 对照 | 原目标：`assemble_any`（标签随机插在字段中），对全部 token 的 CE |
| 处理 | 双前缀：同一批行、同一字段置换，分别以 `False` / `True` 为前缀各前向一次，只对字段 token 求 NLL，`d = NLL_false − NLL_true`，**loss = BCEWithLogits(d, y)**；不叠加 CE |
| 打分 | 既有的 `score()`：K=3 个字段顺序，两臂同 seed；`bayes()` 合并（logsumexp + 训练折先验） |
| 设备 | Kaggle T4，fp16 autocast，`torch.cuda.empty_cache()` 后打分 |
| 不做 | 不扫 K、不扫 lr、不扫 epoch、不加第三臂、不早停 |

## 四、判定门槛

1. **两折都胜过对照**：`AUC_treat(f) > AUC_control(f)`，f ∈ {0,1}。
2. **接入主选后两折都 ≥ +5e-5**：逐折 rank-logit，
   `s = L(main) + 0.10 × (L(treat) − L(control))`，固定 0.10，不扫；
   同时报告 `0.9·L(main) + 0.1·L(treat)` 与直接替换。
3. 两条同时满足 → 补 fold 2/3/4；任一不满足 → 关闭，不生成候选。

## 五、成本与执行

| 阶段 | 估计 |
|---|---|
| 对照 1 epoch | ~1.0 h |
| 处理 1 epoch（双前向） | ~2.0 h |
| 打分 K=3（140k 行 × 2 臂） | ~1.0 h |
| 单折合计 | **~4 h**；两折拆成两个 kernel，避免 9 h 上限 |

私有数据集：`elvisgem/s6e11-nat1-lm-checkpoints`（两折模型权重 2×329 MB + 原始 20k CSV）。
cache 在 kernel 内由 CSV 重建（~10 min），不上传 749 MB 缓存。

## 六、限制（先写清）

- 这是**从已收敛权重继续训练 1 epoch** 的对照，回答"换目标还能不能改进"，不回答"从零训练哪个目标更好"。
- 旧的 +6.67e-5/+1.23e-4 是在 71 成员 bank 上、且成员池不同；与新主选的 +5e-5 门槛不可直接换算。
- 两折各约 2,300 笔留出欺诈；单折 +5e-5 接近配对噪声，两折同向只降低而非消除偶然性。
- 现有五折已被反复用于开发；即使通过，五折扩展也只是私榜改善的证据。

## 六·补 执行记录

| 步骤 | 状态 |
|---|---|
| 本地 64 行 smoke（真实 cache、真实 12 层权重、CPU） | **通过**：两臂各 2 step，`score` K=3 出有限 AUC，`summary.json` 正常写出（小样本 AUC 无意义，只验通路） |
| 起始权重导出 | 两折 `model` 状态 2×329.5 MB（丢弃优化器），打包为私有数据集 `elvisgem/s6e11-nat1-lm-checkpoints` |
| kernel 脚本 | `lm_nat.py`（去 Windows 专用 `__main__` 与 `ctypes.windll`）+ `lm_dual.py` 合并为单文件 `train.py`，py_compile 通过 |
| 两个 kernel | `elvisgem/s6e11-gpt2-dual-fold0` / `fold1`，T4，比赛数据 + 权重数据集，**先只跑 fold 0 验证通路** |

已知执行风险：Kaggle 上 `GPT2TokenizerFast.from_pretrained("gpt2")` 需要联网（已开 `enable_internet`）；cache 重建约 15–25 min；单折约 4 h，按 9 h 上限拆成两个 kernel。

**当前阻塞（2026-11-22 21:50）**：Kaggle 数据集上传卡在 blob 阶段。`~/.kaggle-uploads` 的暂存记录显示 CLI 已拿到 GCS 的 resumable URL（`storage.googleapis.com/upload/...`），但 PUT 一直停在 0%，连 6 KB 的代码包也超过 2 分钟不完成；`kaggle datasets list`、`kernels push` 均正常，`storage.googleapis.com` 根路径可达（HTTP 400）。已排除本地磁盘、代理与 `NO_PROXY` 设置。权重数据集尚未创建，kernel 未推送。

**绕过方案（待定）**：① 本地 RTX 5060 跑 fold 0（nat1 原本就在本机训练，单折约 4 h，有过黑屏史）；② 网络/CLI 修复后重试云端；③ 缩减为 2,000 step 的本地试点（能看方向，但不是预注册的 1 epoch 判定）。

## 六·补二 本地试点实测（2026-11-22 22:12–22:57）

| 项 | 实测 |
|---|---|
| 控制臂 2,000 step（64k 行） | 训练 **6.8 min**（156 行/秒），loss 0.5609；K=2 打分 **16.7 min**；折 0 AUC **0.947567**（该 checkpoint 8 epoch 时为 0.9488，继续 CE 会轻微掉分） |
| 处理臂速度 | 300 step 用了 **259 s**（37 行/秒），约为对照的 **1/4**；两标签顺序前向 + 分块 fp32 CE 后仍如此，说明瓶颈是两次前向/反向，不是显存拷贝（卡上常驻约 7.8/8.15 GB，allocator 保留） |
| 推算 1 epoch | 控制 ~60 min；处理 ~4.2 h；按 K=3 两臂打分各 ~25 min → **单折 ~6 h，两折 ~12 h** |
| 结论 | 本机 8 GB 卡跑完整协议不现实；云端的 T4（15 GB）本可承担，但上传仍卡在 GCS PUT（6 KB 也停在 0%） |

试点只用于"能否训练/速度"，未接入主选、未生成候选，也不作为判定。

## 六·补三 完整 fold 0 运行（2026-11-23 07:36 启动，08:09 暂停）

用户要求暂停，GPU 已释放（0 MiB / 0%），进程已终止。

| 项 | 值 |
|---|---|
| 控制臂进度 | 8,000 / 17,499 步（loss 0.5609→0.5593），**162 行/秒**，每 2,000 步约 6.6 min |
| 已保存产物 | **无**——只在 epoch 结束时写 checkpoint，暂停点没有落盘 |
| 丢失的工作量 | 约 26 min（8,000 步 ≈ 26 min） |
| 重跑成本 | 控制臂 1 epoch 约 60 min，处理臂约 4.6 h，两臂 K=3 打分各约 25 min → 折 0 约 6.5 h |
| 日志 | `runs/fold0_full_paused.log` |

恢复方式（本机空闲时）：

```
LM_WORK=<scratch>/lm_dual_work TAG=nat1 NATURAL=1 LM_DEV=cuda python lm_dual.py \
  --fold 0 --k 3 --ckpt <scratch>/lm_dual_dataset --out <scratch>/fold0_full
```

暂停前控制臂 loss 单调下降（0.5609→0.5593），无异常。

## 六·补四 fold 0 结果与判定（2026-11-23 16:00，**路线关闭**）

| 项 | 对照（原 CE 目标） | 处理（双前缀差 BCE） | 差 |
|---|---|---|---|
| 折 0 AUC（K=3） | 0.948054719 | 0.948090654 | **+3.59e-5** |
| 训练时长 | 57.6 min | 285.5 min | 5.0× |
| 接入主选 · 主口径 | — | — | **−8.320e-5** |
| 接入主选 · 次口径 | — | — | −8.266e-5 |

主选折 0 基线 0.951806920（全 OOF 复算 0.9527723622，与台账一致）。

**诊断（只作解释，不参与判定）**

- α 扫描：0.02 → −1.16e-5；0.05 → −3.42e-5；0.10 → −8.32e-5；0.20 → −2.26e-4；0.35 → −5.56e-4。任何权重都为负，不是"没调好"。
- 残差 `L(处理) − L(对照)` 单独当分数：**AUC 0.4919**，低于随机。
- ρ(处理, 对照) = **0.9775**；ρ(处理, 主选) = 0.9686。
- 残差均值：欺诈 **−0.001655**，正常 **+0.000028** —— 处理让欺诈行相对更像正常，方向是反的。

**判定**：预注册要求"两折都胜过对照，且接入主选每折 ≥ +5e-5"。折 0 单独比对照好 +3.59e-5，但接入后 **−8.32e-5**，且残差信息反向（0.4919）、任何 α 均为负。按停止规则**不跑 fold 1**，路线关闭：双前缀差目标在这套编码器上只学到了"和 CE 几乎一样"，差异部分对主选是噪声且方向不利。

**可重开口子**：若换编码器或前缀构造能让 `t−c` 残差单独 AUC > 0.5 且与主选残差正相关，才值得再跑；单靠调 λ 或权重不成立。

## 七、产物

| 路径 | 内容 |
|---|---|
| `scripts/lm_dual.py` | 数据/模型/打分复用 nat1，新增 `train_dual` 与两臂 runner |
| `kernel_fold{0,1}/` | Kaggle 脚本 kernel 定义 |
| `results/` | 两臂 `oof_0.npy`（K=3 的 ll 数组）、`summary.json`、`blend_eval.json`（判定）、`diagnostic.json`（α 扫描/残差/相关） |
| `runs/` | `fold0_full_paused.log`（08:09 暂停点）、`fold0_full.log`（07:36–16:00 完整运行） |
| `results_pilot/` | 2,000-step 试点的 `summary.json` 与日志（AUC 0.947567；OOF 数组已删，被完整运行取代） |
| `code_dataset/` | 未成功上传的代码数据集草稿（Kaggle GCS PUT 卡在 0%） |
| `scripts/evaluate_blend.py` | 重建主选 OOF、逐折判定 |
| `scripts/diagnose_blend.py` | α 扫描、残差单独 AUC、与主选/对照的秩相关 |
