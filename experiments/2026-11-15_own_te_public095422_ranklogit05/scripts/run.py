from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
DATA = EXP / "data"
RESULTS = EXP / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

CURRENT_PATH = DATA / "current_095422.csv"
OWN_PATH = DATA / "own_te_095128.csv"
SAMPLE_PATH = ROOT / "data" / "sample_submission.csv"
OUTPUT_NAME = "submission_candidate_sriram095422_own_te095128_ranklogit05_test_only.csv"
OUTPUT_PATH = ROOT / "submissions" / OUTPUT_NAME

EXPECTED_HASHES = {
    CURRENT_PATH: "89a8ac8b963b54465c57c0b34b7cbce58ecb8a93d3f19b9ce254eb889cd6f7c2",
    OWN_PATH: "bf559215c6f91e3945f1b932576f366ac74e0ce148ef7f0e5dde0de4e5351adf",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


for path, expected in EXPECTED_HASHES.items():
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"Unexpected input hash for {path.name}: {actual} != {expected}")

current = pd.read_csv(CURRENT_PATH)
own = pd.read_csv(OWN_PATH)
sample = pd.read_csv(SAMPLE_PATH)

if not (list(current.columns) == list(own.columns) == list(sample.columns) == ["id", "is_fraud"]):
    raise ValueError("Expected identical columns: id, target")
if not (len(current) == len(own) == len(sample) == 299_984):
    raise ValueError("Unexpected row count")
if not (current["id"].equals(own["id"]) and current["id"].equals(sample["id"])):
    raise ValueError("ID order mismatch")
if not current["id"].is_unique:
    raise ValueError("Duplicate IDs")

current_p = current["is_fraud"].to_numpy(dtype=np.float64)
own_p = own["is_fraud"].to_numpy(dtype=np.float64)
for name, values in (("current", current_p), ("own", own_p)):
    if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
        raise ValueError(f"Invalid probabilities in {name}")

n = len(current)
current_rank = (rankdata(current_p, method="average") - 0.5) / n
own_rank = (rankdata(own_p, method="average") - 0.5) / n
current_logit = logit(np.clip(current_rank, 1e-7, 1 - 1e-7))
own_logit = logit(np.clip(own_rank, 1e-7, 1 - 1e-7))
prediction = expit(0.95 * current_logit + 0.05 * own_logit)

if not np.isfinite(prediction).all() or not ((prediction > 0) & (prediction < 1)).all():
    raise ValueError("Invalid output probabilities")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
output = pd.DataFrame({"id": current["id"], "is_fraud": prediction})
output.to_csv(OUTPUT_PATH, index=False)

metrics = {
    "design": "One fixed public-leaderboard probe; no weight sweep and no model training",
    "formula": "expit(0.95 * logit(clip((rankdata(current)-0.5)/n, 1e-7, 1-1e-7)) + 0.05 * logit(clip((rankdata(own)-0.5)/n, 1e-7, 1-1e-7)))",
    "current_public_score": 0.95422,
    "own_public_score": 0.95128,
    "matched_independent_oof": None,
    "validation_limit": "Test-only public-leaderboard experiment; improvement would not establish private-leaderboard improvement.",
    "rows": int(n),
    "id_order_matches_sample": True,
    "id_unique": True,
    "finite": True,
    "probability_min": float(prediction.min()),
    "probability_max": float(prediction.max()),
    "input_sha256": {path.name: sha256(path) for path in EXPECTED_HASHES},
    "candidate_file": f"submissions/{OUTPUT_NAME}",
    "candidate_sha256": sha256(OUTPUT_PATH),
    "spearman": {
        "current_vs_own": float(spearmanr(current_p, own_p).statistic),
        "candidate_vs_current": float(spearmanr(prediction, current_p).statistic),
        "candidate_vs_own": float(spearmanr(prediction, own_p).statistic),
    },
    "top500_overlap_with_current": int(len(set(current["id"].iloc[np.argsort(-prediction)[:500]]) & set(current["id"].iloc[np.argsort(-current_p)[:500]]))),
    "candidate_public_score": None,
    "root_submission_changed": False,
}

with (RESULTS / "metrics.json").open("w", encoding="utf-8") as handle:
    json.dump(metrics, handle, ensure_ascii=False, indent=2)
    handle.write("\n")

print(json.dumps(metrics, ensure_ascii=False, indent=2))
