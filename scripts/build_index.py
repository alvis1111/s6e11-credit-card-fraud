"""Generate experiments/INDEX.md from the experiment tree and the root README.

The score mapping is derived from the root README: each section that contains a line
import json
'实验目录：`experiments/<name>/`' inherits the public score written in its own heading
(or the word 未提交/— when the heading has none), so the index cannot drift from the log.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"


def sizes(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**20


def main() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    # heading -> score, applied to the experiment dirs mentioned in that section
    section_score: dict[str, str] = {}
    section_note: dict[str, str] = {}
    cur = ""
    for line in readme.splitlines():
        if line.startswith("## "):
            cur = line[3:].strip()
        m = re.search(r"实验目录：`experiments/([^/`]+)/`", line)
        if m and cur:
            heading = cur
            sm = re.search(r"公共榜\s*\**\s*(0\.9\d{3,6})", heading)
            section_note[m.group(1)] = heading
            if sm:
                section_score[m.group(1)] = sm.group(1)
            elif "未" in heading or "审计" in heading or "筛选" in heading or "复核" in heading or "试验" in heading:
                section_score[m.group(1)] = "未提交"
            else:
                section_score.setdefault(m.group(1), "—")

    rows = []
    # known scores that never got their own submission_record.json
    overrides = {"2026-11-04_gpt2_logit30": "0.95166"}
    for d in sorted(p for p in EXP.iterdir() if p.is_dir()):
        status = ""
        rd = d / "README.md"
        if rd.exists():
            for line in rd.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("状态："):
                    status = line[3:].strip()
                    break
        cands = sorted((d / "results").glob("submission_candidate*.csv")) if (d / "results").is_dir() else []

        # score priority: recorded submission, then a score in the directory name,
        # then the score written in the root README section heading
        score = None
        rec = d / "submission_record.json"
        if rec.exists():
            try:
                data = json.loads(rec.read_text(encoding="utf-8"))
                for key in ("public_score", "user_reported_public_score"):
                    if data.get(key) is not None:
                        score = f"{float(data[key]):.5f}"
                        break
            except (json.JSONDecodeError, ValueError):
                pass
        if score is None:
            nm = re.search(r"0\.9\d{4,5}", d.name)
            if nm:
                score = nm.group(0)
        if score is None:
            score = section_score.get(d.name, "—")
        if score == "—" and cands:
            score = "未提交"
        if score == "—" and not rd.exists():
            score = "内部迭代"
        if score == "—" and rd.exists():
            score = "未提交"
        score = overrides.get(d.name, score)

        status = re.sub(r"\s+", " ", status)
        if not status:
            status = section_note.get(d.name, "—")
        if len(status) > 90:
            status = status[:88] + "…"
        rows.append((d.name, score, len(cands), sizes(d), status))

    lines = [
        "# 实验索引",
        "",
        f"共 {len(rows)} 个实验目录。公共榜分数按优先级取自 `submission_record.json`、目录名、根目录 README 对应章节；"
        "未提交但有候选的记为「未提交」，无提交记录的内部迭代记为「内部迭代」。状态取自各实验 README 首行「状态」，"
        "没有 README 的用根 README 的章节标题。`metrics/`、逐折预测与模型都留在各实验目录内，未做删除。",
        "",
        "| 实验目录 | 公共榜 | 候选文件 | 体积 | 状态 |",
        "|---|---|---:|---:|---|",
    ]
    for name, score, n, mb, status in rows:
        lines.append(f"| [`{name}`]({name}/) | {score} | {n} | {mb:.0f} MB | {status} |")
    lines += [
        "",
        "## 约定",
        "",
        "- 一个实验一个目录，日期前缀；目录内 `scripts/` 只放能独立重跑的脚本，`results/` 放指标与服务端产物，`data/` 放已冻结的外部输入。",
        "- 参数、数据、依赖任一改变必须换新目录，避免复用旧缓存。",
        "- 候选文件同时留在实验 `results/` 与根 `submissions/`，两者字节一致；根 `submission.csv` 始终是最佳版本的副本。",
        "- 通过门槛统一为：整体 OOF 至少 +0.00005 且至少 4/5 折改善；test-only 配方另行标注 OOF=None。",
        "",
    ]
    (EXP / "INDEX.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:8]))
    print(f"... wrote {EXP / 'INDEX.md'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
