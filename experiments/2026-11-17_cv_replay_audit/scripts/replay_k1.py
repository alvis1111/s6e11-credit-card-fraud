"""Rebuild goodpjw2008's CV-backed OOF (K1_O) from their published formula and inputs.

The kernel (Ladder Meets Stack, LB 0.95432) pins every input by SHA-256 and defines:

    ref7 = L(STEP_O['cv_led'])                      # the version-5 CV-led file, OOF side
    dO7  = (MO['s:masaya_gpt2'] + MO['s:gpt2_seed2026']) / 2 - MO['s:megayak_5f_lm']
    a7   = best a on the grid whose per-fold AUC is up in all five folds
    K1_O = ref7 + a7 * dO7                          # claimed OOF AUC 0.952664, public 0.95379

Every pin is verified here before use. The output is the author-protocol replay: it says
what their formula produces on their own OOF arrays, not an independent validation (their
weights saw all five folds, and the test side is fitted on the public rows).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2].parents[0]
EXP = Path(__file__).resolve().parents[1]
SRC = Path("C:/Users/GEM07/AppData/Local/hermes/cache/scratch/k95432_src")

BUNDLE = ROOT / "experiments/2026-11-14_public_lm_recheck/data/bundle/rank1_q17_streams.npz"
WIDE_OOF = ROOT / "experiments/2026-11-11_part12_wide_lm/data/wide_lm_stack_nested.npy"
WIDE_TE = ROOT / "experiments/2026-11-11_part12_wide_lm/data/wide_lm_stack_test.npy"
L7_TE = ROOT / "experiments/2026-11-14_public_lm_recheck/data/lm7/lm7_test_5fold.npy"
LM_TE = ROOT / "experiments/2026-11-14_public_lm_recheck/data/lm7/megalm_test_sha3168.npy"
BANK = ROOT / "experiments/2026-11-13_fusion_layer_ablation/data"
BOARD = ROOT / "experiments/2026-11-17_cv_replay_audit/data/board"

PINS = {
    BUNDLE: "0fe4ab1263a673c8065d7145590b92da440263161bf860ce45f2976b5c4fa56f",
    WIDE_OOF: "69375871698f1adf2b4c666fc7f5180edf00ac6836668353b8e7e4ca43eb2722",
    WIDE_TE: "b37471e6c34a50715284e807d68e15e5f3ad033e72400904f27876b24041f8cc",
    L7_TE: "68639fec79f081e97d40185443fa3903c9db3e62698abb01dfe31dcee217462a",
    LM_TE: "3168779be644a530c6bdc4c141cae168bfc2feb01ac21090c917cc978a7687d3",
    BOARD / "alexchilton_v23_submission.csv": "36686835b6ca3bd805ef578fc50cd62b3cbbe4d2a70275e50d6c38c072d4ad77",
    BOARD / "asteriospanoras_v11_submission.csv": "9ecd6ea1ed92bfaa69e609d5ad2d95f039d7728e1b797f4b537a948399c463fc",
    BOARD / "areebali_v22_submission.csv": "b08485cffab7f66cac99ff7872c8d1d1563128c6d63d88f26dc72452feb1ce14",
    BOARD / "bhuvannr_step10_submission.csv": "ce020d84c6279f5946f94983db6fe68b96a0dd96b5809d0a96ecd263fe586703",
}
BANK_DIGEST = "ddd0b8e8112d49846e415a4ddbead968bce6d50fb8f351785f21a8053f420538"
P12 = ROOT / "experiments/2026-11-11_part12_wide_lm/data/wide_lm_stack_nested.npy"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def U(v):
    return (rankdata(v) - 0.5) / len(v)


def L(v):
    return logit(U(v))


def one(X):
    return np.column_stack([X, np.ones(len(X))])


def main() -> None:
    for path, digest in PINS.items():
        assert path.exists(), f"missing {path}"
        got = sha(path)
        assert got == digest, f"{path.name}: {got} != {digest}"
    bank = sorted(p for p in BANK.glob("*.npy") if p.name.startswith(("oof_", "test_")))
    assert len(bank) == 140
    assert hashlib.sha256("".join(sha(p) for p in bank).encode()).hexdigest() == BANK_DIGEST
    print("all pins verified: 9 files + the 140-file bank", flush=True)

    Z = np.load(BUNDLE, allow_pickle=False)
    y, FOLD = Z["y_train"].astype(int), Z["folds"]
    NAMES = [str(s) for s in Z["stream_names"]]
    auc = lambda s: roc_auc_score(y, s)
    XO = np.column_stack([L(Z["oof_" + n]) for n in NAMES])
    XT = np.column_stack([L(Z["test_" + n]) for n in NAMES])
    AT = L(Z["test_anchor_095370"])
    W_OOF, W_T = L(np.load(WIDE_OOF)), L(np.load(WIDE_TE))

    b4 = np.linalg.lstsq(one(np.column_stack([XT, W_T])), AT, rcond=None)[0]
    A_OOF = one(np.column_stack([XO, W_OOF])) @ b4
    print(f"replayed 0.95370 file on OOF: AUC {auc(A_OOF):.6f}", flush=True)

    REF_OOF = A_OOF + 0.06 * (XO[:, NAMES.index("lm7_5fold")] - XO[:, NAMES.index("megayak_5f_lm")])
    U0 = U(AT + 0.06 * (L(np.load(L7_TE)) - L(np.load(LM_TE))))

    recipes = json.loads((SRC / "RECIPE_JSON.json").read_text(encoding="utf-8"))
    steps = json.loads((SRC / "STEP_JSON.json").read_text(encoding="utf-8"))
    KEYS = list(recipes["bold"])

    def member(k, part):
        if k.startswith("s:"):
            return L(Z[f"{part}_{k[2:]}"])
        if k.startswith("b:"):
            return L(np.load(BANK / f"{part}_{k[2:]}.npy"))
        return W_OOF if part == "oof" else W_T

    MIX_O = {r: (1 - sum(w.values())) * REF_OOF for r, w in recipes.items()}
    SUM_O = {r: np.zeros(len(y)) for r in steps}
    for k in KEYS:
        o = member(k, "oof")
        for r, w in recipes.items():
            MIX_O[r] = MIX_O[r] + w[k] * o
        for r, w in steps.items():
            SUM_O[r] = SUM_O[r] + w[k] * o

    FROM = {"joint": "areeb", "cv_led": "areeb", "step1": "areeb", "step2_half": "step1", "step2": "step1",
            "step3": "step2", "step4": "step3", "step5": "step4", "step6": "step4", "step7": "step6",
            "step8": "step7", "step9": "step7"}
    P4_O = 1.5 * MIX_O["bold"] - 0.5 * MIX_O["balanced"]
    STEP_O = {"areeb": P4_O}
    for r, w in steps.items():
        STEP_O[r] = (1 - sum(w.values())) * L(STEP_O[FROM[r]]) + SUM_O[r]

    ref7 = L(STEP_O["cv_led"])
    A0 = auc(ref7)
    F7 = [FOLD == f for f in range(5)]
    F0 = np.array([roc_auc_score(y[i], ref7[i]) for i in F7])
    MO = {k: member(k, "oof") for k in KEYS}
    dO7 = (MO["s:masaya_gpt2"] + MO["s:gpt2_seed2026"]) / 2 - MO["s:megayak_5f_lm"]

    A7 = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
    TF = {a: np.array([roc_auc_score(y[i], (ref7 + a * dO7)[i]) for i in F7]) for a in A7}
    GA = {a: 1e5 * (auc(ref7 + a * dO7) - A0) for a in A7}
    PICK = [max(A7, key=lambda a: np.delete(TF[a] - TF[0.0], f).mean()) for f in range(5)]
    NEST7 = [1e5 * (TF[PICK[f]][f] - TF[0.0][f]) for f in range(5)]
    up_all = [a for a in A7[1:] if (TF[a] > TF[0.0]).all()]
    a7 = max(up_all, key=lambda a: (TF[a] - TF[0.0]).mean()) if up_all else 0.0
    K1_O = ref7 + a7 * dO7
    np.save(EXP / "results" / "K1_O.npy", K1_O)
    np.save(EXP / "results" / "ref7.npy", ref7)

    p12 = np.load(P12)
    p12_folds = np.array([roc_auc_score(y[i], p12[i]) for i in F7])
    k1_folds = np.array([roc_auc_score(y[i], K1_O[i]) for i in F7])

    out = {
        "source": "goodpjw2008/s6e11-lm-ladder-ladder-meets-stack-lb-0-95432",
        "replayed_anchor_auc": float(auc(A_OOF)),
        "ref7_auc": float(A0),
        "a7": float(a7),
        "K1_O_auc": float(auc(K1_O)),
        "claimed_K1_O": 0.952664,
        "grid": {f"{a:.2f}": {"gain_1e5": round(GA[a], 2), "folds_up": int((TF[a] > TF[0.0]).sum())} for a in A7},
        "nested_a7_selection": {"picks": PICK, "mean_1e5": round(float(np.mean(NEST7)), 2),
                                "folds_up": int(sum(v > 0 for v in NEST7))},
        "part12_auc_same_rows": float(roc_auc_score(y, p12)),
        "per_fold": {"ref7": F0.tolist(), "K1_O": k1_folds.tolist(), "part12": p12_folds.tolist()},
        "K1_vs_part12_per_fold_wins": int((k1_folds > p12_folds).sum()),
        "protocol_note": ("author replay: weights fitted on test rows and reused on OOF; a7 chosen on all five folds; "
                          "the nested picks show what an honest per-fold choice would have given"),
    }
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    (EXP / "results" / "replay_k1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("ref7_auc", "a7", "K1_O_auc", "claimed_K1_O",
                                          "part12_auc_same_rows", "K1_vs_part12_per_fold_wins")}, indent=2))
    print("per-fold K1_O :", np.round(k1_folds, 6).tolist())
    print("per-fold p12  :", np.round(p12_folds, 6).tolist())
    print("grid:", out["grid"])
    print("nested a choice:", out["nested_a7_selection"])


if __name__ == "__main__":
    main()
