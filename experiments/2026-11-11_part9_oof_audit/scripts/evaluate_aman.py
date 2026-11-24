import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
DATA = EXP / "data" / "aman_vault"
SOURCE = EXP / "sources" / "aman_vault"
RESULTS = EXP / "results"
RESULTS.mkdir(exist_ok=True)

EXPECTED_BASE_OOF = 0.9525651344492125
EXPECTED_PART12_OOF_SHA = "69375871698f1adf2b4c666fc7f5180edf00ac6836668353b8e7e4ca43eb2722"
EXPECTED_PART12_TEST_SHA = "b37471e6c34a50715284e807d68e15e5f3ad033e72400904f27876b24041f8cc"
MEMBERS = {
    "newton12": "newton_cholesky_12stream",
    "bpe_s24": "s24_chimera_bpe_synergy",
    "dediluted": "sovereign_dediluted_0952572",
    "trigen": "trigen_native_logodds_hybrid",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rank_logit(values):
    values = np.asarray(values, dtype=float)
    ranks = (rankdata(values, method="average") - 0.5) / len(values)
    return logit(np.clip(ranks, 1e-7, 1 - 1e-7))


train = pd.read_csv(PROJECT / "data" / "train.csv", usecols=["is_fraud"])
test = pd.read_csv(PROJECT / "data" / "test.csv", usecols=["id"])
y = train["is_fraud"].to_numpy(dtype=int)
expected_folds = np.empty(len(y), dtype=np.int8)
for fold, (_, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
    expected_folds[valid] = fold
published_folds = np.load(SOURCE / "folds_skf5_seed42.npy", allow_pickle=False).reshape(-1)
assert np.array_equal(published_folds, expected_folds), "Published folds differ from seed=42 StratifiedKFold"

manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
part12_oof_path = PROJECT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy"
part12_test_path = PROJECT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_test.npy"
assert sha256(part12_oof_path) == EXPECTED_PART12_OOF_SHA
assert sha256(part12_test_path) == EXPECTED_PART12_TEST_SHA
part12_oof = np.load(part12_oof_path, allow_pickle=False).astype(float)
part12_test = np.load(part12_test_path, allow_pickle=False).astype(float)
base_auc = roc_auc_score(y, part12_oof)
assert abs(base_auc - EXPECTED_BASE_OOF) < 1e-12
base_folds = [roc_auc_score(y[published_folds == f], part12_oof[published_folds == f]) for f in range(5)]
base_z_oof = rank_logit(part12_oof)
base_z_test = rank_logit(part12_test)

report = {
    "protocol": {
        "baseline": "Part 12 wide_lm_stack only; no Part 9 in this screen",
        "formula": "expit(0.9 * rank_logit(Part12) + 0.1 * rank_logit(member))",
        "rank": "(rankdata(x)-0.5)/n, clipped to [1e-7,1-1e-7]",
        "weights_tested": [0.1],
        "selection": "maximum OOF gain, only if gain >= 0.00005 and at least 4/5 folds improve",
        "multiple_comparison_note": "Four fixed member screens; exploratory OOF, not independent nested validation",
    },
    "source": {
        "dataset": "amanatar/s6e11-sovereign-oof-test-and-orthogonal-vault",
        "license": "CC0-1.0",
        "folds_match_seed42": True,
        "folds_sha256": sha256(SOURCE / "folds_skf5_seed42.npy"),
    },
    "baseline": {
        "oof_auc": base_auc,
        "fold_aucs": base_folds,
        "part12_oof_sha256": EXPECTED_PART12_OOF_SHA,
        "part12_test_sha256": EXPECTED_PART12_TEST_SHA,
    },
    "members": {},
    "selected_candidate": None,
}

for short, stem in MEMBERS.items():
    oof_path = DATA / f"oof_{stem}.npy"
    test_path = DATA / f"test_{stem}.npy"
    for path in (oof_path, test_path):
        assert path.exists(), f"Missing {path}"
        assert sha256(path) == manifest[path.name]["sha256"], f"Hash mismatch: {path.name}"
    oof = np.load(oof_path, allow_pickle=False).astype(float)
    test_values = np.load(test_path, allow_pickle=False).astype(float)
    assert oof.shape == (len(y),) and test_values.shape == (len(test),)
    assert np.isfinite(oof).all() and np.isfinite(test_values).all()
    own_auc = roc_auc_score(y, oof)
    own_folds = [roc_auc_score(y[published_folds == f], oof[published_folds == f]) for f in range(5)]
    blend_oof = expit(0.9 * base_z_oof + 0.1 * rank_logit(oof))
    blend_auc = roc_auc_score(y, blend_oof)
    blend_folds = [roc_auc_score(y[published_folds == f], blend_oof[published_folds == f]) for f in range(5)]
    deltas = [new - old for new, old in zip(blend_folds, base_folds)]
    passed = blend_auc - base_auc >= 0.00005 and sum(d > 0 for d in deltas) >= 4
    report["members"][short] = {
        "stem": stem,
        "oof_sha256": sha256(oof_path),
        "test_sha256": sha256(test_path),
        "own_oof_auc": own_auc,
        "own_manifest_auc": manifest[oof_path.name]["oof_auc"],
        "own_auc_absolute_difference": abs(own_auc - manifest[oof_path.name]["oof_auc"]),
        "own_fold_aucs": own_folds,
        "spearman_with_part12_oof": float(spearmanr(part12_oof, oof).statistic),
        "blend_oof_auc": blend_auc,
        "blend_gain": blend_auc - base_auc,
        "blend_fold_aucs": blend_folds,
        "fold_deltas": deltas,
        "improved_folds": sum(d > 0 for d in deltas),
        "passed": passed,
    }

eligible = [(m["blend_gain"], short) for short, m in report["members"].items() if m["passed"]]
if eligible:
    gain, short = max(eligible)
    stem = MEMBERS[short]
    member_test = np.load(DATA / f"test_{stem}.npy", allow_pickle=False).astype(float)
    prediction = expit(0.9 * base_z_test + 0.1 * rank_logit(member_test))
    blend_auc = report["members"][short]["blend_oof_auc"]
    filename = f"submission_candidate_part12_aman_{short}_ranklogit10_oof_{blend_auc:.6f}.csv"
    local_path = RESULTS / filename
    submission = pd.DataFrame({"id": test["id"], "is_fraud": prediction})
    submission.to_csv(local_path, index=False)
    archived_path = PROJECT / "submissions" / filename
    shutil.copyfile(local_path, archived_path)
    assert len(submission) == 299984 and submission["id"].is_unique
    assert np.isfinite(prediction).all() and ((prediction > 0) & (prediction < 1)).all()
    assert sha256(local_path) == sha256(archived_path)
    report["selected_candidate"] = {
        "member": short,
        "file": f"submissions/{filename}",
        "rows": len(submission),
        "sha256": sha256(local_path),
        "public_lb": None,
        "note": "Part 12 baseline passed; current Part12/Part9 combo not changed by this script",
    }

(RESULTS / "aman_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps({
    "baseline": base_auc,
    "members": {k: {"own": v["own_oof_auc"], "blend": v["blend_oof_auc"], "gain": v["blend_gain"], "folds": v["improved_folds"], "passed": v["passed"]} for k, v in report["members"].items()},
    "selected_candidate": report["selected_candidate"],
}, indent=2))
