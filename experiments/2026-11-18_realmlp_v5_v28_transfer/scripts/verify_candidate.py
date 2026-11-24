"""Independent check of the K1 + 0.15*(v5 - v28) candidate (2026-11-18).

Recomputes the OOF metric from the two RealMLP OOF files and the K1 vector, rebuilds the test
side from the archived K1 submission, and compares both with the reviewer's numbers. Nothing
is taken on trust except the input files themselves, whose hashes are checked first.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
SRC = Path(r"C:/Users/GEM07/Documents/Codex/2026-11-01/https-www-kaggle-com-competitions-playground/outputs/evidence_review_2026-11-18")
W = 0.15
SHA = {
    "v5_oof": "763a02adcfde258035bff0c9499328b1674651d3b507cd9eb999d91514667844",
    "v28_oof": "0e6f163836ad6c1ec93b284fd51ffeefe34995ad7879bc6240730bc1000e3245",
    "candidate": "a75a4fb2717d453e811c378da4ce5735c8148f2c4ab4e824ab8491f1cf274e80",
}


def L(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return logit(np.clip((rankdata(v) - 0.5) / len(v), 1e-7, 1 - 1e-7))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    out = {"weights": W}
    for tag, path in (("v5_oof", SRC / "v5" / "oof_preds.csv"), ("v28_oof", SRC / "v28" / "oof_preds.csv"),
                      ("candidate", SRC / "submission_k1_realmlp_v5_v28.csv")):
        got = sha(path)
        out[f"sha_{tag}"] = {"path": path.name, "got": got, "matches_reviewer": got == SHA[tag]}
    print(json.dumps(out, indent=2), flush=True)

    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["id", "is_fraud"])
    k1 = np.load(ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy")
    v5 = pd.read_csv(SRC / "v5" / "oof_preds.csv")
    v28 = pd.read_csv(SRC / "v28" / "oof_preds.csv")
    assert len(v5) == len(v28) == len(k1) == len(y)
    assert (v5.id.to_numpy() == np.arange(len(v5))).all() and (v28.id.to_numpy() == np.arange(len(v28))).all()
    assert (y.id.to_numpy() == np.arange(len(y))).all()

    oof = L(k1) + W * (L(v5.is_fraud) - L(v28.is_fraud))
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y.is_fraud))
    base = roc_auc_score(y.is_fraud, k1)
    cand = roc_auc_score(y.is_fraud, oof)
    per = [float(roc_auc_score(y.is_fraud[va], oof[va]) - roc_auc_score(y.is_fraud[va], k1[va])) for _, va in splits]
    out["oof"] = {"base_auc": float(base), "candidate_auc": float(cand), "delta": float(cand - base),
                  "per_fold_delta": per, "folds_better": int(sum(d > 0 for d in per)),
                  "reviewer_delta": 5.330445669204931e-05, "reviewer_per_fold": [2.4867909822812173e-05, 3.192629247861234e-05, 1.1952085318533978e-04, 1.613248764475994e-05, 9.304145031430178e-05],
                  "max_abs_diff_per_fold": float(np.max(np.abs(np.array(per) - np.array([2.4867909822812173e-05, 3.192629247861234e-05, 1.1952085318533978e-04, 1.613248764475994e-05, 9.304145031430178e-05]))))}
    # also the both-fold-ranked convention
    yv = np.concatenate([y.is_fraud[va] for _, va in splits])
    pb = np.concatenate([L(k1[va]) for _, va in splits])
    pc = np.concatenate([L(oof[va]) for _, va in splits])
    out["oof"]["both_fold_ranked_delta"] = float(roc_auc_score(yv, pc) - roc_auc_score(yv, pb))

    # test side: rebuild from the archived K1 submission and the two RealMLP test files
    k1_test = pd.read_csv(ROOT / "final_selection" / "submission_cv_0.95379.csv")
    v5_t = pd.read_csv(SRC / "v5" / "submission.csv")
    v28_t = pd.read_csv(SRC / "v28" / "submission.csv")
    cand_t = pd.read_csv(SRC / "submission_k1_realmlp_v5_v28.csv")
    assert len(k1_test) == len(v5_t) == len(v28_t) == len(cand_t)
    for name, frame in (("k1", k1_test), ("v5", v5_t), ("v28", v28_t)):
        assert (frame.id.to_numpy() == cand_t.id.to_numpy()).all(), f"{name} ids misaligned"
    rebuilt = L(k1_test.is_fraud) + W * (L(v5_t.is_fraud) - L(v28_t.is_fraud))
    r_rebuilt = rankdata(rebuilt)
    r_cand = rankdata(cand_t.is_fraud)
    out["test"] = {"rank_exact_match": bool((r_rebuilt == r_cand).all()),
                   "max_abs_prob_diff": float(np.max(np.abs(expit(rebuilt) - cand_t.is_fraud.to_numpy()))),
                   "spearman_like_rank_agreement": float((r_rebuilt == r_cand).mean())}
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    (EXP / "results" / "verify_candidate.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("OOF " + json.dumps({k: out["oof"][k] for k in ("base_auc", "candidate_auc", "delta", "folds_better", "max_abs_diff_per_fold", "both_fold_ranked_delta")}), flush=True)
    print("TEST " + json.dumps(out["test"]), flush=True)


if __name__ == "__main__":
    main()
