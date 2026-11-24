"""Pre-registered single-weight probe: 90% current 0.95424 + 10% goodpjw2008 step7 (0.95417).

Design fixed before the candidate exists:
  inputs    current : submissions/submission_candidate_sriram095422_own_te095128_ranklogit05_test_only.csv
                      (root submission.csv, public 0.95424, sha 04152fd4...)
            step7   : goodpjw2008/s6e11-lm-ladder-forecast-the-board-lb-0-95417, output
                      submission.csv (public 0.95417, sha d143a60b...)
  transform L(x) = logit(clip((rankdata(x, average) - 0.5) / n, 1e-7, 1 - 1e-7))
  formula   expit(0.90 * L(current) + 0.10 * L(step7))
  weight    one fixed point. The two files have rank correlation 0.999759 (label-free),
            so a small weight is the only defensible choice without an OOF signal; this
            is recorded before the probe, not chosen after seeing a score.
  gate      adopt only if the user's submitted public score exceeds 0.95424; otherwise
            keep 0.95424 and close this line. No second weight, no sweep.
  limits    test-only public-leaderboard experiment; no matched OOF, so a public gain
            would not establish a private gain.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
DATA = EXP / "data"
RESULTS = EXP / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

CURRENT_PATH = DATA / "current_095424.csv"
STEP7_PATH = DATA / "step7_095417.csv"
SAMPLE_PATH = ROOT / "data" / "sample_submission.csv"
OUTPUT_NAME = "submission_candidate_public095424_step7_ranklogit10_test_only.csv"
OUTPUT_PATH = ROOT / "submissions" / OUTPUT_NAME

EXPECTED_HASHES = {
    CURRENT_PATH: "04152fd4352264e811618a9e05bf6fca3c54c82f9e1135e70ce76324fb183c04",
    STEP7_PATH: "d143a60b14b4a8cc1ed963f846f5b0ebe6a28989e92b363d7e7c06595299ac15",
}
WEIGHT = 0.10


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


for path, expected in EXPECTED_HASHES.items():
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"Unexpected input hash for {path.name}: {actual} != {expected}")

current = pd.read_csv(CURRENT_PATH)
step7 = pd.read_csv(STEP7_PATH)
sample = pd.read_csv(SAMPLE_PATH)

if not (list(current.columns) == list(step7.columns) == list(sample.columns) == ["id", "is_fraud"]):
    raise ValueError("Expected identical columns: id, is_fraud")
if not (len(current) == len(step7) == len(sample) == 299_984):
    raise ValueError("Unexpected row count")
if not (current["id"].equals(step7["id"]) and current["id"].equals(sample["id"])):
    raise ValueError("ID order mismatch")
if not current["id"].is_unique:
    raise ValueError("Duplicate IDs")

cur_p = current["is_fraud"].to_numpy(np.float64)
new_p = step7["is_fraud"].to_numpy(np.float64)
for name, values in (("current", cur_p), ("step7", new_p)):
    if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
        raise ValueError(f"Invalid probabilities in {name}")

n = len(cur_p)
L = lambda v: logit(np.clip((rankdata(v, method="average") - 0.5) / n, 1e-7, 1 - 1e-7))
prediction = expit((1 - WEIGHT) * L(cur_p) + WEIGHT * L(new_p))

if not np.isfinite(prediction).all() or not ((prediction > 0) & (prediction < 1)).all():
    raise ValueError("Invalid output probabilities")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"id": current["id"], "is_fraud": prediction}).to_csv(OUTPUT_PATH, index=False)

metrics = {
    "design": f"One pre-registered fixed weight ({WEIGHT}); no sweep, no model training",
    "formula": f"expit({1 - WEIGHT:.2f} * L(current_095424) + {WEIGHT:.2f} * L(step7_095417))",
    "inputs": {
        "current_095424": {"sha256": EXPECTED_HASHES[CURRENT_PATH], "public_score": 0.95424},
        "step7_095417": {"sha256": EXPECTED_HASHES[STEP7_PATH], "public_score": 0.95417,
                         "source": "goodpjw2008/s6e11-lm-ladder-forecast-the-board-lb-0-95417"},
    },
    "matched_independent_oof": None,
    "validation_limit": "Test-only public-leaderboard blend; a public gain would not establish a private gain.",
    "rows": int(n),
    "id_order_matches_sample": True,
    "id_unique": True,
    "finite": True,
    "probability_min": float(prediction.min()),
    "probability_max": float(prediction.max()),
    "spearman": {
        "current_vs_step7": float(spearmanr(cur_p, new_p).statistic),
        "candidate_vs_current": float(spearmanr(prediction, cur_p).statistic),
        "candidate_vs_step7": float(spearmanr(prediction, new_p).statistic),
    },
    "top500_overlap_with_current": int(len(set(np.argsort(-prediction)[:500]) & set(np.argsort(-cur_p)[:500]))),
    "candidate_file": f"submissions/{OUTPUT_NAME}",
    "candidate_sha256": sha256(OUTPUT_PATH),
    "candidate_public_score": None,
    "root_submission_changed": False,
}
(RESULTS / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(metrics, ensure_ascii=False, indent=2))
