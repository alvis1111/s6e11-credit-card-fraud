"""Build and validate the fixed 80% depth-2 + 20% previous-ensemble submission."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(parents=True, exist_ok=True)
PREVIOUS = ROOT / "experiments" / "2026-11-01_lb_0.94762" / "runs"
D2_PATH = ROOT / "experiments" / "2026-11-01_continue" / "runs" / "experiment3.npz"
WEIGHTS = {"lgb_old": 0.05, "xgb_old": 0.07, "cat_old": 0.08, "xgb_depth2": 0.80}

train = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"])
test = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])
sample = pd.read_csv(ROOT / "data" / "sample_submission.csv")
y = train["is_fraud"].to_numpy(dtype=np.int8)
oof = np.zeros(len(train))
pred = np.zeros(len(test))
for variant in ("lgb_old", "xgb_old", "cat_old"):
    for fold in range(5):
        z = np.load(PREVIOUS / f"{variant}_fold{fold}.npz")
        oof[z["index"]] += WEIGHTS[variant] * z["val"]
        pred += WEIGHTS[variant] * z["pred"] / 5

d2 = np.load(D2_PATH)
oof += WEIGHTS["xgb_depth2"] * d2["d2_s42_oof"]
pred += WEIGHTS["xgb_depth2"] * d2["d2_s42_pred"]

fold_id = np.empty(len(y), dtype=np.int8)
for fold, (_, val_idx) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
    fold_id[val_idx] = fold
fold_aucs = {str(fold): roc_auc_score(y[fold_id == fold], oof[fold_id == fold]) for fold in range(5)}
overall_auc = roc_auc_score(y, oof)

previous_root = ROOT / "submission.csv"
backup = ROOT / "submissions" / "submission_d2_oof_0.947538.csv"
if previous_root.exists() and not backup.exists():
    shutil.copy2(previous_root, backup)

submission = pd.DataFrame({"id": test["id"], "is_fraud": pred})
candidate = ROOT / "submissions" / "submission_candidate_oof_0.947699.csv"
submission.to_csv(candidate, index=False)
shutil.copy2(candidate, previous_root)
shutil.copy2(candidate, OUT / "submission_candidate.csv")

roundtrip = pd.read_csv(candidate)
assert roundtrip.columns.tolist() == ["id", "is_fraud"]
assert len(roundtrip) == len(test) == len(sample) == 299984
assert roundtrip["id"].is_unique
assert roundtrip["id"].equals(test["id"])
assert roundtrip["id"].equals(sample["id"])
assert np.isfinite(roundtrip["is_fraud"]).all()
assert roundtrip["is_fraud"].between(0, 1).all()

sha256 = hashlib.sha256(candidate.read_bytes()).hexdigest()
assert hashlib.sha256(previous_root.read_bytes()).hexdigest() == sha256
metrics = {
    "recipe": WEIGHTS,
    "oof_auc": overall_auc,
    "fold_auc": fold_aucs,
    "rows": len(roundtrip),
    "ids_exact_match_test_and_sample": True,
    "ids_unique": True,
    "finite": True,
    "prediction_min": float(roundtrip["is_fraud"].min()),
    "prediction_max": float(roundtrip["is_fraud"].max()),
    "prediction_mean": float(roundtrip["is_fraud"].mean()),
    "sha256": sha256,
    "submission": str(candidate.relative_to(ROOT)),
    "public_leaderboard": "not_submitted",
}
(OUT / "validation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
np.savez(OUT / "final_oof.npz", oof=oof, fold=fold_id)
print(json.dumps(metrics, indent=2), flush=True)
