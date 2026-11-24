"""Reproduce the fixed public 65% Part 12 + 35% Part 9 test-only recipe."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
DATA = EXPERIMENT / "data"
RESULTS = EXPERIMENT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
PART12_PATH = ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_test.npy"
PART9_PATH = DATA / "part9_test.npy"
PART12_SHA256 = "b37471e6c34a50715284e807d68e15e5f3ad033e72400904f27876b24041f8cc"
PART9_SHA256 = "e899205391b8755e82a2ae6b06fb1e026ef29132e4bcdbfad96535d7f5608abd"
CURRENT_BEST_SHA256 = "ec61a3c82c6b4c71cf5a1e4c269c8ebae6f55d951f53f7c180a1f6e10a558679"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public_rank_logit(x):
    """Exact endpoint convention from the reviewed public implementation."""
    x = np.asarray(x, dtype=np.float64)
    r = (rankdata(x, method="average") - 0.5) / len(x)
    return logit(np.clip(r, 1e-7, 1 - 1e-7))


assert sha256(PART12_PATH) == PART12_SHA256
assert sha256(PART9_PATH) == PART9_SHA256
assert sha256(ROOT / "submissions" / "submission_best_0.95285.csv") == CURRENT_BEST_SHA256
part12 = np.load(PART12_PATH, allow_pickle=False).astype(np.float64)
part9 = np.load(PART9_PATH, allow_pickle=False).astype(np.float64)
test = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])
sample_ids = pd.read_csv(ROOT / "data" / "sample_submission.csv", usecols=["id"])
assert part12.shape == (299984,) and part9.shape == (299984,) and len(test) == 299984
assert np.isfinite(part12).all() and np.isfinite(part9).all()
assert ((part12 >= 0) & (part12 <= 1)).all() and ((part9 >= 0) & (part9 <= 1)).all()
assert test["id"].is_unique and test["id"].equals(sample_ids["id"])

score = 0.65 * public_rank_logit(part12) + 0.35 * public_rank_logit(part9)
prediction = expit(score)
filename = "submission_candidate_part12_part9_ranklogit65_35_test_only.csv"
result_path = RESULTS / filename
pd.DataFrame({"id": test["id"], "is_fraud": prediction}).to_csv(result_path, index=False)
archive_path = ROOT / "submissions" / filename
shutil.copyfile(result_path, archive_path)
check = pd.read_csv(archive_path)
assert len(check) == 299984 and check["id"].is_unique
assert check["id"].equals(test["id"]) and check["id"].equals(sample_ids["id"])
assert np.isfinite(check["is_fraud"]).all() and check["is_fraud"].between(0, 1).all()
assert result_path.read_bytes() == archive_path.read_bytes()

part12_rank = rankdata(part12, method="average") / len(part12)
part9_rank = rankdata(part9, method="average") / len(part9)
metrics = {
    "source": "https://www.kaggle.com/datasets/goodpjw2008/s6e11-fraud-series-artifacts",
    "source_license": "CC0-1.0",
    "reference_recipe": "Fraud Signal Lab / Alex 2026-11-09 reviewed implementation, as documented in reviews/decision1.md",
    "reference_public_score_from_review": 0.95300,
    "reference_score_status": "Author-reported in the supplied review; not independently obtained from the official Kaggle leaderboard in this run.",
    "formula": "expit(0.65 * logit(clip((rankdata(part12)-0.5)/n,1e-7,1-1e-7)) + 0.35 * logit(clip((rankdata(part9)-0.5)/n,1e-7,1-1e-7)))",
    "inputs": {
        "part12": {
            "file": str(PART12_PATH.relative_to(ROOT)),
            "bytes": PART12_PATH.stat().st_size,
            "sha256": sha256(PART12_PATH),
            "dtype_on_disk": str(np.load(PART12_PATH, mmap_mode="r", allow_pickle=False).dtype),
            "min": float(part12.min()),
            "max": float(part12.max()),
        },
        "part9": {
            "file": str(PART9_PATH.relative_to(ROOT)),
            "bytes": PART9_PATH.stat().st_size,
            "sha256": sha256(PART9_PATH),
            "dtype_on_disk": str(np.load(PART9_PATH, mmap_mode="r", allow_pickle=False).dtype),
            "min": float(part9.min()),
            "max": float(part9.max()),
        },
    },
    "diagnostics": {
        "rows": len(part9),
        "all_finite": True,
        "spearman_part12_part9": float(spearmanr(part12, part9).statistic),
        "rank_mean_absolute_difference": float(np.mean(np.abs(part12_rank - part9_rank))),
        "rank_max_absolute_difference": float(np.max(np.abs(part12_rank - part9_rank))),
        "row_order_basis": "Dataset metadata declares test.csv row order; arrays contain no explicit IDs. Local test/sample_submission IDs were used only for output construction and validation.",
    },
    "oof": None,
    "validation_status": "Fixed public recipe test-set control only. No matching Part 9 OOF/nested array was found; no final-blend OOF was fabricated and no local AUC improvement is claimed.",
    "candidate": {
        "path": str(archive_path.relative_to(ROOT)),
        "rows": len(check),
        "sha256": sha256(archive_path),
        "min": float(check["is_fraud"].min()),
        "max": float(check["is_fraud"].max()),
        "root_submission_modified": False,
    },
    "current_best": {
        "public_lb": 0.95285,
        "sha256": sha256(ROOT / "submissions" / "submission_best_0.95285.csv"),
    },
}
(RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
np.savez_compressed(RESULTS / "predictions.npz", test=prediction)
print(json.dumps(metrics, indent=2), flush=True)
