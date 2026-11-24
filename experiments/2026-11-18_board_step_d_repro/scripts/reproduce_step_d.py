"""Reproduce goodpjw2008's board-model step D on the test rows (2026-11-18 plan, phase 1).

The notebook publishes every pinned input hash and every fixed step vector, so step D can be
rebuilt without touching the board model: build the 0.95442 file, walk the 0.95447 / 0.95450 /
0.95479 chain with the published 1.5x and TabM steps, then apply the published STEP_D weights.

This script only uses the test side (299,984 rows). Nothing is fitted: every weight is taken
verbatim from the notebook text, so the output either matches the author's file or the inputs
differ.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
BOARD = ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "data" / "board"
BUNDLE = ROOT / "experiments" / "2026-11-14_public_lm_recheck" / "data" / "bundle" / "rank1_q17_streams.npz"
WIDE_T = ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_test.npy"
WIDE_O = ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy"
BANK = EXP / "data" / "raw"
TABM_T = ROOT / "experiments" / "2026-11-18_new_oof_hunt" / "data" / "busyaprime" / "tabm_test.npy"

PIN = {
    "base_ours": ("goodpjw2008_v9_submission.csv", "4d88b6f6dc7612df8d5ff9d77799748815b79f9762103341c0be48aa3dd45c1d"),
    "base_bhuv": ("bhuvannr_step10_submission.csv", "ce020d84c6279f5946f94983db6fe68b96a0dd96b5809d0a96ecd263fe586703"),
    "rmlp_v15": ("yekenot_realmlp_pytabkit_v15_submission.csv", "b1462d0c7f64a48a4739acc4e68673d63e4648660744acb734b6770bc5207055"),
    "rmlp_v28": ("yekenot_realmlp_pytorch_v28_submission.csv", "c8ff11aeedb8e7a6268a1617ae14133f2dc7fa347a581f3cceed0ac6d44bfc98"),
    "stack": ("alexchilton_v23_submission.csv", "36686835b6ca3bd805ef578fc50cd62b3cbbe4d2a70275e50d6c38c072d4ad77"),
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def U(v):
    return (rankdata(v) - 0.5) / len(v)


def L(v):
    return logit(U(v))


def main() -> None:
    report = {"pins": {}, "chain": {}}
    T = {}
    for k, (name, digest) in PIN.items():
        p = BOARD / name
        got = sha(p)
        report["pins"][k] = {"file": name, "match": got == digest}
        assert got == digest, f"pin mismatch: {k}"
        T[k] = pd.read_csv(p)["is_fraud"].to_numpy(np.float64)
    assert sha(BUNDLE).startswith("0fe4ab12"), "bundle hash changed"
    assert sha(WIDE_T) == "b37471e6c34a50715284e807d68e15e5f3ad033e72400904f27876b24041f8cc"
    assert sha(TABM_T).startswith("bb8be804"), "tabm test hash changed"

    bank = sorted(p for p in BANK.glob("*.npy") if p.name.startswith(("oof_", "test_")))
    bank_digest = hashlib.sha256("".join(sha(p) for p in bank).encode()).hexdigest()
    report["bank"] = {"files": len(bank), "digest": bank_digest,
                      "match": bank_digest.startswith("ddd0b8e8")}
    assert report["bank"]["match"], "OOF bank changed"

    Z = np.load(BUNDLE, allow_pickle=False)
    y, FOLD = Z["y_train"].astype(int), Z["folds"]

    def member(k: str, part: str):
        if k.startswith("s:"):
            v = Z[f"{part}_{k[2:]}"]
        elif k.startswith("b:"):
            v = np.load(BANK / f"{part}_{k[2:]}.npy")
        elif k == "wide":
            v = np.load(WIDE_T if part == "test" else WIDE_O)
        elif k == "x:Sold":
            v = T["stack"]
        elif k == "x:rmlpnew":
            v = T["rmlp_v15"]
        elif k == "x:rmlpold":
            v = T["rmlp_v28"]
        elif k == "x:tabm":
            v = np.load(TABM_T).astype(np.float64)
        else:
            raise KeyError(k)
        return L(v)

    D = L(T["rmlp_v15"]) - L(T["rmlp_v28"])
    TOP = np.mean([U(L(T[b]) + 0.4 * D) for b in ("base_ours", "base_bhuv")], axis=0)

    STEPS = {}
    src = EXP / "data" / "step_vectors.json"
    STEPS = json.loads(src.read_text(encoding="utf-8"))

    def apply(w, base):
        return (1 - sum(w.values())) * base + sum(v * member(k, "test") for k, v in w.items())

    FILE_B = apply(STEPS["B"], L(TOP))
    B15 = U(L(TOP) + 1.5 * (L(U(FILE_B)) - L(TOP)))
    FILE_C = apply(STEPS["C"], L(B15))
    TD = L(np.load(TABM_T).astype(np.float64)) - L(T["rmlp_v28"])
    S_T = np.mean([U(L(T[b]) + 0.4 * D + 0.15 * TD) for b in ("base_ours", "base_bhuv")], axis=0)
    V18 = L(B15) + 1.5 * (L(U(FILE_C)) - L(B15))
    V19 = U(L(U(V18)) + (L(S_T) - L(TOP)))
    FILE_D = apply(STEPS["D"], L(V19))

    ids = pd.read_csv(BOARD / PIN["base_ours"][0])["id"].to_numpy()
    assert len(ids) == len(FILE_D)
    out = pd.DataFrame({"id": ids, "is_fraud": U(FILE_D)})
    out.to_csv(EXP / "results" / "reproduced_step_d.csv", index=False)
    report["chain"] = {"rows": int(len(FILE_D)),
                       "step_b_weight": round(float(sum(STEPS["B"].values())), 6),
                       "step_c_weight": round(float(sum(STEPS["C"].values())), 6),
                       "step_d_weight": round(float(sum(STEPS["D"].values())), 6),
                       "step_d_members": len(STEPS["D"])}
    (EXP / "results" / "repro_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
