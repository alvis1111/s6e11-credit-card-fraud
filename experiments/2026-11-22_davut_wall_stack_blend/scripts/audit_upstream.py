"""Audit upstream notebooks for DavutKursun's wall stack (2026-11-22).

Checks:
1. Extract code/markdown references to realmlp, lm_gpt2_seed2027, oof_bank, and
   early-stopping / validation-label usage from:
   - s6e11-what-worked-what-didn-t-lb-0-9526.ipynb
   - s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep.ipynb
   - s6e11-the-0-9526-wall-who-still-adds-signal.ipynb
2. Verify that davut_wall/submission.csv matches test_wall_stack.csv :: stack_all.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
SRC = EXP / "data" / "sources"
WALL = EXP / "data" / "davut_wall"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inspect_nb(path: Path, keywords: tuple[str, ...]) -> list[dict]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    hits = []
    for i, c in enumerate(nb["cells"]):
        txt = "".join(c.get("source", []))
        low = txt.lower()
        if any(k in low for k in keywords):
            hits.append({"cell": i, "type": c["cell_type"], "snippet": txt[:1800]})
    return hits


def main() -> None:
    sub = pd.read_csv(WALL / "submission.csv")
    tw = pd.read_csv(WALL / "test_wall_stack.csv")
    assert (sub["id"].to_numpy() == tw["id"].to_numpy()).all(), "id mismatch"
    max_diff = float(np.max(np.abs(sub["is_fraud"].to_numpy() - tw["stack_all"].to_numpy())))
    exact_eq = bool(np.array_equal(sub["is_fraud"].to_numpy(), tw["stack_all"].to_numpy()))

    print(f"submission.csv vs test_wall_stack.csv::stack_all -> exact_eq={exact_eq}, max_abs_diff={max_diff:.3e}")

    hits_log = inspect_nb(
        SRC / "s6e11-what-worked-what-didn-t-lb-0-9526.ipynb",
        ("realmlp", "lm_gpt2", "storyteller", "val_auc", "early", "oof_bank"),
    )
    print(f"\n--- s6e11-what-worked-what-didn-t-lb-0-9526.ipynb ({len(hits_log)} matching cells) ---")
    for h in hits_log:
        print(f"\n[Cell {h['cell']} ({h['type']})]\n{h['snippet']}")

    hits_lm = inspect_nb(
        SRC / "s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep.ipynb",
        ("cfg.update", "def fit(", "val_idx", "save", "oof_scores", "test_scores"),
    )
    print(f"\n--- s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep.ipynb ({len(hits_lm)} matching cells) ---")
    for h in hits_lm:
        print(f"\n[Cell {h['cell']} ({h['type']})]\n{h['snippet'][:1200]}")

    report = {
        "files_sha256": {
            str(p.relative_to(EXP)).replace("\\", "/"): {"sha256": sha256(p), "bytes": p.stat().st_size}
            for p in sorted((EXP / "data").rglob("*")) if p.is_file()
        },
        "submission_vs_test_wall_stack_all": {"exact_equal": exact_eq, "max_abs_diff": max_diff},
        "matching_cells_log": len(hits_log),
        "matching_cells_lm": len(hits_lm),
    }
    (EXP / "results" / "upstream_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
