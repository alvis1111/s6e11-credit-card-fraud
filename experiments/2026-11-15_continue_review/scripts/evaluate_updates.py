"""Evaluate the 2026-11-15 GPT-2 test update and validate Aman's fixed 0.95390 output.

No training and no weight search. The GPT-2 candidate changes only the test-time
array for s:gpt2_seed2026 from fold-0 to the author's five-fold mean. Its OOF is
therefore unchanged. Aman's candidate is the byte-identical notebook output; its
companion bundle was not publicly downloadable, so its OOF is author-reported only.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments" / "2026-11-15_continue_review"
PREV = ROOT / "experiments" / "2026-11-14_public_lm_recheck"
BANK = ROOT / "experiments" / "2026-11-13_fusion_layer_ablation" / "data"
GPT = EXP / "gpt2_s2026"
AMAN = EXP / "sources" / "aman_095390" / "output"
RESULTS = EXP / "results"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank_frac(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return (rankdata(v) - 0.5) / len(v)


def logit_rank(v) -> np.ndarray:
    return logit(rank_frac(v))


def rank_corr(a, b) -> float:
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    # Parse the incumbent recipe rather than retyping its 87 weights.
    text = (PREV / "sources" / "areeb_095388_code.py").read_text(encoding="utf-8")
    ns: dict = {}
    exec(text.split("INPUT = Path")[0], ns)
    weights = ns["WEIGHTS"]
    z = np.load(PREV / "data" / "bundle" / "rank1_q17_streams.npz", allow_pickle=False)
    wide = logit_rank(np.load(ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_test.npy"))
    lm7 = np.load(PREV / "data" / "lm7" / "lm7_test_5fold.npy")
    lm = np.load(PREV / "data" / "lm7" / "megalm_test_sha3168.npy")
    gpt_f0 = np.load(GPT / "gpt2_s2026_test_f0.npy")
    gpt_5f = np.load(GPT / "gpt2_s2026_test_5fold.npy")
    assert len(gpt_f0) == len(gpt_5f) == 299_984
    assert np.isfinite(gpt_f0).all() and np.isfinite(gpt_5f).all()
    assert np.array_equal(rankdata(z["test_gpt2_seed2026"]), rankdata(gpt_f0))

    def member(key: str, updated_gpt: bool = False) -> np.ndarray:
        if updated_gpt and key == "s:gpt2_seed2026":
            return logit_rank(gpt_5f)
        if key.startswith("s:"):
            return logit_rank(z["test_" + key[2:]])
        if key.startswith("b:"):
            return logit_rank(np.load(BANK / f"test_{key[2:]}.npy"))
        return wide

    at = logit_rank(z["test_anchor_095370"])
    u0 = rank_frac(at + 0.06 * (logit_rank(lm7) - logit_rank(lm)))

    def score(updated_gpt: bool = False) -> np.ndarray:
        return (1 - sum(weights.values())) * logit(u0) + sum(
            w * member(k, updated_gpt=updated_gpt) for k, w in weights.items()
        )

    sample = pd.read_csv(ROOT / "data" / "sample_submission.csv")
    base = rank_frac(score(False))
    base_path = PREV / "results" / "submission_candidate_areeb_095388.csv"
    assert sha256(base_path) == ns["OUT_SHA"]
    base_saved = pd.read_csv(base_path)["is_fraud"].to_numpy()
    assert np.array_equal(rankdata(base), rankdata(base_saved))
    base_csv_max_abs_diff = float(np.max(np.abs(base - base_saved)))

    updated = rank_frac(score(True))
    updated_path = RESULTS / "submission_candidate_areeb_095388_gpt2026_test5fold_test_only.csv"
    sample[["id"]].assign(is_fraud=updated).to_csv(updated_path, index=False, lineterminator="\n")

    # Validate Aman's downloaded output against the hash printed by Kaggle itself.
    aman_src = AMAN / "submission.csv"
    log_raw = json.loads((AMAN / "s6e11-2nd-order-curved-ladder-probit-lb-0-95390.log").read_text(encoding="utf-8"))
    log_text = "".join(x.get("data", "") for x in log_raw)
    expected_aman = re.search(r"Submission SHA-256: ([0-9a-f]{64})", log_text).group(1)
    assert sha256(aman_src) == expected_aman
    aman_df = pd.read_csv(aman_src)
    assert aman_df["id"].equals(sample["id"])
    assert len(aman_df) == 299_984
    assert np.isfinite(aman_df["is_fraud"]).all()
    assert aman_df["is_fraud"].between(0, 1).all()
    assert aman_df["is_fraud"].nunique() == len(aman_df)
    aman_path = RESULTS / "submission_candidate_aman_sat_b4_095390_test_only.csv"
    shutil.copyfile(aman_src, aman_path)
    assert sha256(aman_path) == expected_aman

    seed_metrics = json.loads((PREV / "results" / "seed_difference.json").read_text(encoding="utf-8"))["pairs"]["gpt2_s2026_minus_masaya"]
    aman_oof = float(re.search(r"oof_SatB4 \(Surg\) : 5F AUC = ([0-9.]+)", log_text).group(1))
    areeb_oof = float(re.search(r"areeb_095388\s+\| 5F AUC = ([0-9.]+)", log_text).group(1))

    result = {
        "current_best_public_lb": 0.95388,
        "current_best_sha256": ns["OUT_SHA"],
        "gpt2_update": {
            "source_dataset": "goodpjw2008/s6e11-target-first-gpt2-seed-2026",
            "test_5fold_sha256": sha256(GPT / "gpt2_s2026_test_5fold.npy"),
            "old_bundle_member_matches_fold0_ranks": True,
            "weights_changed": False,
            "matched_final_oof": None,
            "oof_note": "Only the test-time fold averaging changes; the incumbent OOF is unchanged.",
            "part12_fixed_difference_oof_delta": seed_metrics["delta_vs_part12"],
            "part12_fixed_difference_folds_improved": seed_metrics["folds_improved"],
            "part12_gate_passed": seed_metrics["passed_gate"],
            "test5_vs_fold0_spearman": rank_corr(gpt_5f, gpt_f0),
            "candidate_vs_current_spearman": rank_corr(updated, base),
            "candidate_vs_current_top500_overlap": float(len(set(np.argsort(-updated)[:500]).intersection(np.argsort(-base)[:500])) / 500),
            "candidate": str(updated_path.relative_to(ROOT)).replace("\\", "/"),
            "candidate_sha256": sha256(updated_path),
            "public_lb": None,
        },
        "aman_095390": {
            "source_notebook": "amanatar/s6e11-2nd-order-curved-ladder-probit-lb-0-95390",
            "author_reported_public_lb": 0.95390,
            "author_reported_areeb_oof_auc": areeb_oof,
            "author_reported_sat_b4_oof_auc": aman_oof,
            "author_reported_oof_delta": aman_oof - areeb_oof,
            "author_reported_folds_improved": 5,
            "locally_recomputed_oof": False,
            "bundle_downloadable": False,
            "output_matches_kaggle_log_sha256": True,
            "candidate_vs_current_spearman": rank_corr(aman_df["is_fraud"].to_numpy(), base),
            "candidate": str(aman_path.relative_to(ROOT)).replace("\\", "/"),
            "candidate_sha256": sha256(aman_path),
            "public_lb_locally_confirmed": None,
        },
    }
    (RESULTS / "evaluation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
