"""Reproduce Rishabh V16/V17 using the exact input hashes pinned by V17 source."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2]
DATA = WORK / "work" / "2026-11-23_review" / "local" / "data"
HISTORY = HERE / "history"
EXPECTED = {
    "dennis_v52": (HISTORY / "dennis52" / "submission.csv", "5778007f7a64fa8510c2d782ae5d2b4302f8ff06ee202874541c654da3802619"),
    "monya_v7": (HISTORY / "monya7" / "submission.csv", "cf47d8c085b70b96ec7d39c619d9867a4699b0065b63fd1486b587221a7629ef"),
    "mirza_v8": (HISTORY / "mirza8" / "submission.csv", "2f601c4b098903aff52a7e3151864d12f68adee5c4d778a449c68ddf5931db49"),
    "daoviet_v18": (HISTORY / "daoviet18" / "submission.csv", "672aad3025cf08ca379bca8790d1211c5adb7eaaa3462e4896072c0b93a26271"),
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

sample_path = DATA / "sample_submission.csv"
test_path = DATA / "playground-series-s6e11" / "test.csv"
sample = pd.read_csv(sample_path)
test_df = pd.read_csv(test_path)
assert len(sample) == len(test_df) == 299984
assert sample["id"].is_unique and test_df["id"].equals(sample["id"])

paths = {}
for name, (path, expected) in EXPECTED.items():
    actual = sha(path)
    assert actual == expected, f"{name}: expected {expected}, got {actual}"
    paths[name] = str(path)

def to_logit(path):
    df = pd.read_csv(path).set_index("id", verify_integrity=True)
    assert set(df.index) == set(sample.id)
    p = df.loc[sample.id, "is_fraud"].to_numpy(np.float64)
    assert np.isfinite(p).all()
    r = rankdata(p)
    return logit((r - 0.5) / len(r))

L_dennis = to_logit(EXPECTED["dennis_v52"][0])
L_monya = to_logit(EXPECTED["monya_v7"][0])
L_mirza = to_logit(EXPECTED["mirza_v8"][0])
L_daoviet = to_logit(EXPECTED["daoviet_v18"][0])

# Exact V17 source formulas; V16 is the reconstructed anchor before the V17 residual.
inn_v16 = (L_mirza + L_daoviet) / 2.0 - L_dennis
lim_v16 = np.quantile(np.abs(inn_v16), 0.95)
L_v16 = L_dennis + (0.035 / (1.0 + np.abs(L_dennis) / 3.0)) * np.clip(inn_v16, -lim_v16, lim_v16)
models = np.column_stack([L_v16, L_dennis, L_monya, L_mirza, L_daoviet])
weights = np.array([0.45, 0.25, 0.15, 0.10, 0.05])
L_consensus = np.dot(models, weights)
gap = L_consensus - L_v16
lim = np.quantile(np.abs(gap), 0.96)
step = 0.05  # Source code value; prose formula says 0.06.
L_cand = L_v16 + (step / (1.0 + np.abs(L_v16) / 3.5)) * np.clip(gap, -lim, lim)

flags = ["is_new_merchant", "is_foreign_transaction", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
cl = ((test_df.cvv_retry_count == 0) & (test_df.prior_disputes == 0) & ~test_df[flags].astype(bool).any(axis=1)).to_numpy()
v, m = test_df.velocity_score.to_numpy(), test_df.merchant_risk_score.to_numpy()
expanded_zones = (m < 13.1) | ((v <= 5.8) & (m <= 20.0)) | (cl & (v <= 4.1) & (m <= 34.3)) | (cl & (v <= 6.0) & (m <= 25.0))
assert expanded_zones.sum() == 17280

def anchored(values):
    raw_ranks = rankdata(values)
    ranks = rankdata(raw_ranks - 2.0 * len(raw_ranks) * expanded_zones)
    return (ranks - 0.5) / len(ranks)

out_dir = HERE / "candidates"
out_dir.mkdir(exist_ok=True)
outputs = {}
for version, values, filename, score_note in [
    ("v16", L_v16, "submission_rishabh_v16_reproduced_author_report_0.95727.csv", "author report 0.95727; not owner-verified"),
    ("v17", L_cand, "submission_rishabh_v17_reproduced_target_unverified.csv", "source target 0.95729+; not a verified score"),
]:
    pred = anchored(values)
    assert np.isfinite(pred).all()
    frame = pd.DataFrame({"id": sample.id, "is_fraud": pred})
    path = out_dir / filename
    frame.to_csv(path, index=False, lineterminator="\n")
    outputs[version] = {"path": str(path), "rows": len(frame), "sha256": sha(path), "score_note": score_note}

# The currently downloadable author output is V18, not V17; preserve it separately.
author = HERE / "author_output" / "submission.csv"
author_copy = out_dir / "submission_rishabh_latest_v18_author_output_unverified.csv"
shutil.copyfile(author, author_copy)
outputs["v18_author_output"] = {
    "path": str(author_copy), "rows": len(pd.read_csv(author_copy)), "sha256": sha(author_copy),
    "score_note": "latest author output; log says V18 and claims 0.9574+, not owner-verified",
}
manifest = {
    "source": "rishabhbafnaiiitd/s6e11-beginner-to-sota-guide-lb-0-95727",
    "source_version_read": 17,
    "inputs": {name: {"path": paths[name], "sha256": expected} for name, (_, expected) in EXPECTED.items()},
    "zone_rows": int(expanded_zones.sum()),
    "v17_code_step": step,
    "outputs": outputs,
    "matched_oof": False,
}
(HERE / "reproduction_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(json.dumps(manifest, indent=2))
