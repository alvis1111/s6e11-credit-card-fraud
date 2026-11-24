# experiments/

一个实验一个目录，日期前缀。目录约定：

| 子目录/文件 | 内容 |
|---|---|
| `README.md` | 结果、预注册门槛、失败原因与限制；提交状态（已提交/未提交）必须与 `submission_record.json` 一致 |
| `scripts/` | 能独立重跑的脚本（不含缓存） |
| `results/` | 指标 JSON、OOF/test 数组、候选文件 |
| `data/` | 已冻结的外部输入 |
| `logs/` | 运行日志 |
| `MANIFEST.json` | 由 `scripts/build_manifest.py` 生成：每个文件的相对路径、字节数、SHA-256、角色分类 |

## MANIFEST 覆盖情况（2026-11-18 重建）

- **66/67 个目录**已有 MANIFEST，共 **2,981 个文件、9.73 GB**（2026-11-18 全量重建）。
- 唯一例外：`2026-11-02_tabm_gpu_lr0005/`。该目录约 15,137 个文件，绝大部分是 `vendor/` 下解包的 torch 运行库（约 507 MB），逐个哈希没有审计价值。需要时可单独生成。
- 历史目录（2026-11-01 ～ 2026-11-13）的 MANIFEST 是 2026-11-15 补建的，**没有重跑任何实验**；哈希对应的是当时遗留的文件，不表示这些目录当前可直接复现。

## 重新生成

```bash
python scripts/build_manifest.py experiments/<tag> [more tags ...]
python scripts/build_index.py      # 重建 INDEX.md
python scripts/check_project.py    # 一致性检查，必须 ALL CONSISTENT
```

注意：Windows 大小写不敏感，若目录内已有手写的 `manifest.json`，`build_manifest.py` 写出的 `MANIFEST.json` 会覆盖它。生成前先确认大小写形式。

2026-11-18 起，`build_manifest.py` **不再把 MANIFEST 自身写进文件清单**——此前每个 MANIFEST 都有一条指向自己、哈希永远对不上的记录，全仓共 66 条。旧目录已按新规则全量重建，`self-referential 0`。

## 全量审计（2026-11-18）

`scripts/audit_project.py` 会重算每个 MANIFEST 里列出的文件哈希、检查清单外文件、缺失文件、重复提交与索引行数。本轮结果：**72 个实验目录、71 个有 MANIFEST、3,235 个文件 / 10.54 GB 全部重算，0 处哈希不符、0 个未登记文件**；唯一例外是 `2026-11-02_tabm_gpu_lr0005`（15k 文件的 vendor 树）。结果存于 `experiments/AUDIT_2026-11-18.json`。

已知冗余：`submissions/` 里有 19 组同哈希文件（历史 best 与 candidate 副本），约 130 MB，可按需清理。
