"""Verify downloaded 2026-11-28 public-LB hedge candidates (format, ID alignment, SHA-256, rank correlations)."""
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
        "name": "cartoonistbeard_1128",
        "file": "cartoonistbeard_submission.csv",
        "kernel": "cartoonistbeard/ps6e11-eda-xgb-blend-do-not-copy",
        "last_run_utc": "2026-11-28 06:26:42 UTC",
        "score_desc_rank": 1,
        "author_claimed_lb": None,
        "author_expected_sha256": None,
        "formula_note": "0.87 * tarunsingh931(0.95762) + 0.13 * 5-fold GPU depth-2 XGBoost (OOF 0.951643); #1 on Kaggle scoreDescending",
    },
    {
        "name": "areeb_v26_095779",
        "file": "areeb_v26_submission.csv",
        "kernel": "areebbb/s6e11-which-signals-rank-fraud-lb-0-95779",
        "last_run_utc": "2026-11-28 08:50:39 UTC",
        "score_desc_rank": 2,
        "author_claimed_lb": 0.95779,
        "author_expected_sha256": "2461b2eebdf845638df7580cc2375685f9f75ccc9c34005ec5a1abb6cdc6dba3",
        "formula_note": "Rank-scaled 18% XGBoost + 82% alpha-1.5 public ranking; author-reported LB 0.95779, log SHA verified",
    },
    {
        "name": "dennis_1128eve",
        "file": "dennis_1128eve_submission.csv",
        "kernel": "dennis6886/s6e11-fraud-signal-rank-fusion-four-refinements",
        "last_run_utc": "2026-11-28 11:24:16 UTC",
        "score_desc_rank": 3,
        "author_claimed_lb": None,
        "author_expected_sha256": "1005d23f74e18760d226c706a54bf33677c510490645f2c7f50991cba3830fa4",
        "formula_note": "rank(L(areeb_0.95779) + 0.08 * clip(L(tarun_0.95762) - L(areeb_0.95779), +-q98.5)); proof JSON SHA verified",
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
    v54_path = ROOT / "submissions" / "submission_candidate_dennis_v54_public_0.95748.csv"
    v54 = pd.read_csv(v54_path)["is_fraud"].to_numpy(np.float64)

    records = []
    vectors: dict[str, np.ndarray] = {}
    for spec in CANDIDATES:
        path = DATA / spec["file"]
        assert path.is_file(), f"Missing {path}"
        digest = sha256_file(path)
        if spec["author_expected_sha256"] is not None:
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
            "author_sha_match": (
                None if spec["author_expected_sha256"] is None else (digest == spec["author_expected_sha256"])
            ),
            "rows": int(len(df)),
            "unique_values": int(len(np.unique(vals))),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "mean": float(vals.mean()),
            "spearman_vs_v54_095748": float(spearmanr(vals, v54)[0]),
            "spearman_vs_primary_58705235": float(spearmanr(vals, prim)[0]),
            "matched_oof": None,
            "gem_submitted_score": 0.95779,
            "gem_submitted_ref": {
                "cartoonistbeard_1128": 59054177,
                "areeb_v26_095779": 59054202,
                "dennis_1128eve": 59054215,
            }[spec["name"]],
        })

    pairwise = {}
    names = list(vectors.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pairwise[f"{a}__vs__{b}"] = float(spearmanr(vectors[a], vectors[b])[0])

    out = {
        "verified_at": "2026-11-28",
        "scope": "public_backup_slot2_only",
        "private_primary_unchanged": {
            "ref": 58705235,
            "path": "final_selection/submission_cv_0.95393.csv",
            "oof_auc": 0.9527723622444482,
            "public_lb": 0.95393,
            "sha256": sha256_file(ROOT / "final_selection" / "submission_cv_0.95393.csv"),
        },
        "previous_public_backup_retired": {
            "ref": 58998856,
            "path": "submissions/submission_candidate_dennis_v54_public_0.95748.csv",
            "public_lb": 0.95748,
            "sha256": sha256_file(v54_path),
        },
        "promoted_public_backup": {
            "ref": 59054202,
            "path": "final_selection/submission_public_0.95779.csv",
            "public_lb": 0.95779,
            "sha256": sha256_file(ROOT / "final_selection" / "submission_public_0.95779.csv"),
        },
        "candidates": records,
        "pairwise_spearman": pairwise,
    }
    (RESULTS / "verification.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Wrote", RESULTS / "verification.json")
    for r in records:
        print(
            f"  [OK] #{r['score_desc_rank']} {r['name']:22s} sha={r['sha256'][:16]} "
            f"author_sha={r['author_sha_match']} rho_v54={r['spearman_vs_v54_095748']:.7f} "
            f"rho_prim={r['spearman_vs_primary_58705235']:.7f}"
        )


if __name__ == "__main__":
    main()
