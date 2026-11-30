"""Verify downloaded 2026-11-30 final public-LB hedge candidates (format, ID alignment, SHA-256, correlations)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
DATA = EXP / "data"
RESULTS = EXP / "results"

CANDIDATES = [
    {
        "name": "kaliden_095801",
        "file": "kaliden_095801_submission.csv",
        "kernel": "kalidenaiarys/s6e11-independent-fold-check-0-95801-lb",
        "last_run_utc": "2026-11-30 11:21:04 UTC",
        "score_desc_rank": 1,
        "author_claimed_lb": 0.95801,
        "author_expected_sha256": "357fdee1e3faaa2fedee0b450e74803a9acd583c7bf37399f620346d137e8ffa",
        "formula_note": "Rishabh 0.95798 (Z1-Z14 floors on 28,548 test rows) + Areeb 0.95799 + locked-holdout pairwise correction; #1 on Kaggle scoreDescending, log SHA verified",
    },
    {
        "name": "areeb_v32_095799",
        "file": "areeb_v32_095799_submission.csv",
        "kernel": "areebbb/s6e11-the-small-rank-shift-that-hit-0-95799",
        "last_run_utc": "2026-11-30 09:40:27 UTC",
        "score_desc_rank": 2,
        "author_claimed_lb": 0.95799,
        "author_expected_sha256": "f161437d63aec7acbcbd87556bc8d6018cbb99456530b64b84fdd0411cf974ff",
        "formula_note": "n32_shrink on 0.95798 anchor; byte-identical to asteriospanoras v31 (10:35 UTC); author log VERIFIED DEFAULT 0.95799 SHA matched",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    test_ids = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "test.csv", usecols=["id"])["id"].to_numpy()
    prim = pd.read_csv(ROOT / "final_selection" / "submission_cv_0.95393.csv")["is_fraud"].to_numpy(np.float64)
    cur2_path = ROOT / "final_selection" / "submission_public_0.95779.csv"
    if not cur2_path.is_file():
        cur2_path = ROOT / "submissions" / "submission_candidate_areeb_v26_public_0.95779.csv"
    cur2 = pd.read_csv(cur2_path)["is_fraud"].to_numpy(np.float64)

    records = []
    vectors: dict[str, np.ndarray] = {}
    for spec in CANDIDATES:
        path = DATA / spec["file"]
        assert path.is_file(), f"Missing {path}"
        digest = sha256_file(path)
        assert digest == spec["author_expected_sha256"], (
            f"SHA mismatch for {spec['name']}: got {digest}, expected {spec['author_expected_sha256']}"
        )
        df = pd.read_csv(path)
        assert list(df.columns) == ["id", "is_fraud"], list(df.columns)
        assert len(df) == 299984, len(df)
        assert (df["id"].to_numpy() == test_ids).all(), "ID mismatch vs test.csv"
        vals = df["is_fraud"].to_numpy(np.float64)
        assert np.isfinite(vals).all(), "Non-finite values"
        assert (vals > 0.0).all() and (vals < 1.0).all(), (float(vals.min()), float(vals.max()))
        vectors[spec["name"]] = vals
        records.append({
            **spec,
            "path": f"data/{spec['file']}",
            "bytes": int(path.stat().st_size),
            "sha256": digest,
            "author_sha_match": True,
            "rows": int(len(df)),
            "unique_values": int(len(np.unique(vals))),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "mean": float(vals.mean()),
            "spearman_vs_prev_095779": float(spearmanr(vals, cur2)[0]),
            "spearman_vs_primary_58705235": float(spearmanr(vals, prim)[0]),
            "matched_oof": None,
            "gem_submitted_score": {"kaliden_095801": 0.95800, "areeb_v32_095799": 0.95799}[spec["name"]],
            "gem_submitted_ref": {"kaliden_095801": 59156731, "areeb_v32_095799": 59156738}[spec["name"]],
        })

    out = {
        "verified_at": "2026-11-30",
        "scope": "public_backup_slot2_only",
        "private_primary_unchanged": {
            "ref": 58705235,
            "path": "final_selection/submission_cv_0.95393.csv",
            "oof_auc": 0.9527723622444482,
            "public_lb": 0.95393,
            "sha256": sha256_file(ROOT / "final_selection" / "submission_cv_0.95393.csv"),
        },
        "current_public_backup_before_submit": {
            "ref": 59054202,
            "path": str(cur2_path.relative_to(ROOT)).replace("\\", "/"),
            "public_lb": 0.95779,
            "sha256": sha256_file(cur2_path),
        },
        "candidates": records,
        "pairwise_spearman": {
            "kaliden_095801__vs__areeb_v32_095799": float(
                spearmanr(vectors["kaliden_095801"], vectors["areeb_v32_095799"])[0]
            )
        },
    }
    (RESULTS / "verification.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Wrote", RESULTS / "verification.json")
    for r in records:
        print(
            f"  [OK] #{r['score_desc_rank']} {r['name']:18s} sha={r['sha256'][:16]} "
            f"rho_095779={r['spearman_vs_prev_095779']:.7f} rho_prim={r['spearman_vs_primary_58705235']:.7f}"
        )


if __name__ == "__main__":
    main()
