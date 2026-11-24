"""Rebuild goodpjw's step-E out-of-fold vector from the published kernel and compare it with
the current private pick on the same rows and folds (2026-11-18).

Port of the "The step on labelled rows" section of
goodpjw2008/s6e11-board-model-realmlp-lb-0-95482 (now ...-0-95489), with every pinned input
verified by SHA-256 first. The author's own printed values are asserted (within 0.15 of the
rounded numbers) before the step-E vector is used for anything.

The OOF side is IN-SAMPLE by construction: the step weights saw all five folds and three inputs
(the two base files and alex's stack) are replayed from a test-side linear fit. Those limits are
recorded next to every number this script emits.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
NB = ROOT / "experiments" / "2026-11-18_board_step_d_repro" / "data" / "current_notebook_v4.txt"
BUNDLE = ROOT / "experiments" / "2026-11-14_public_lm_recheck" / "data" / "bundle" / "rank1_q17_streams.npz"
BANK = ROOT / "experiments" / "2026-11-18_board_step_d_repro" / "data" / "raw"
WIDE_OOF = ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_nested.npy"
WIDE_TE = ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_test.npy"
TABM_OOF = ROOT / "experiments" / "2026-11-18_new_oof_hunt" / "data" / "busyaprime" / "tabm_oof.npy"
TABM_TE = ROOT / "experiments" / "2026-11-18_new_oof_hunt" / "data" / "busyaprime" / "tabm_test.npy"
PINNED = ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "data" / "board"
V15_OOF = EXP / "data" / "rmlp_pytabkit" / "oof_preds.csv"
V28_OOF = ROOT / "experiments" / "2026-11-18_realmlp_v5_v28_transfer" / "data" / "v28" / "oof_preds.csv"
K1 = ROOT / "experiments" / "2026-11-17_cv_replay_audit" / "results" / "K1_O.npy"
V5_OOF = ROOT / "experiments" / "2026-11-18_realmlp_v5_v28_transfer" / "data" / "v5" / "oof_preds.csv"

SHA = {
    "bundle": ("0fe4ab1263a673c8065d7145590b92da440263161bf860ce45f2976b5c4fa56f", BUNDLE),
    "wide_oof": ("69375871698f1adf2b4c666fc7f5180edf00ac6836668353b8e7e4ca43eb2722", WIDE_OOF),
    "wide_te": ("b37471e6c34a50715284e807d68e15e5f3ad033e72400904f27876b24041f8cc", WIDE_TE),
    "tabm_oof": ("aa0f917f7a4727377cbd349970cc45240137d2a5e589c1ab00a33972789eafcd", TABM_OOF),
    "tabm_test": ("bb8be80481656526e179e4132cc1e1a5086ffb685c88c39cbad905b10b23a94b", TABM_TE),
    "v15_sub": ("b1462d0c7f64a48a4739acc4e68673d63e4648660744acb734b6770bc5207055", PINNED / "yekenot_realmlp_pytabkit_v15_submission.csv"),
    "v28_sub": ("c8ff11aeedb8e7a6268a1617ae14133f2dc7fa347a581f3cceed0ac6d44bfc98", PINNED / "yekenot_realmlp_pytorch_v28_submission.csv"),
    "base_ours": ("4d88b6f6dc7612df8d5ff9d77799748815b79f9762103341c0be48aa3dd45c1d", PINNED / "goodpjw2008_v9_submission.csv"),
    "base_bhuv": ("ce020d84c6279f5946f94983db6fe68b96a0dd96b5809d0a96ecd263fe586703", PINNED / "bhuvannr_step10_submission.csv"),
    "stack": ("36686835b6ca3bd805ef578fc50cd62b3cbbe4d2a70275e50d6c38c072d4ad77", PINNED / "alexchilton_v23_submission.csv"),
}
BANK_DIGEST = "ddd0b8e8112d49846e415a4ddbead968bce6d50fb8f351785f21a8053f420538"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def U(v):
    return (rankdata(v) - 0.5) / len(v)


def L(v):
    return logit(U(v))


def parse_weights():
    text = NB.read_text(encoding="utf-8", errors="ignore")
    blocks = re.findall(r'"""\s*(\{"s:megayak_5f_lm".*?\})\s*"""', text, re.S)
    names = ["STEP_B", "STEP_A", "STEP_C", "STEP_D", "STEP_Q2", "STEP_E1", "STEP_E2", "STEP_F"]
    assert len(blocks) == len(names), (len(blocks), names)
    out = {n: json.loads(b) for n, b in zip(names, blocks)}
    sizes = {k: len(v) for k, v in out.items()}
    assert sizes == {"STEP_B": 90, "STEP_A": 90, "STEP_C": 90, "STEP_D": 91,
                     "STEP_Q2": 91, "STEP_E1": 91, "STEP_E2": 91, "STEP_F": 91}, sizes
    return out


def main() -> None:
    report: dict = {"inputs": {}, "author_checks": [], "limits": [
        "OOF side is in-sample: the step weights saw all five folds",
        "base_ours / base_bhuv / stack have no OOF and are replayed from a test-side linear fit",
        "step weights were chosen with public scores in the model",
    ]}

    for name, (digest, path) in SHA.items():
        got = sha256(path)
        assert got == digest, (name, got, digest)
        report["inputs"][name] = {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": got, "bytes": path.stat().st_size}
    bank_files = sorted(p for p in BANK.glob("*.npy") if p.name.startswith(("oof_", "test_")))
    digest = hashlib.sha256("".join(sha256(p) for p in bank_files).encode()).hexdigest()
    assert digest == BANK_DIGEST, digest
    report["inputs"]["bank"] = {"files": len(bank_files), "digest": digest}

    y = pd.read_csv(ROOT / "data" / "playground-series-s6e11" / "train.csv", usecols=["id", "is_fraud"])
    ids = y.id.to_numpy()
    yv = y.is_fraud.to_numpy()
    z = np.load(BUNDLE, allow_pickle=False)
    assert np.array_equal(z["y_train"].astype(int), yv), "bundle labels differ from train.csv"
    fold = z["folds"].astype(int)
    assert set(np.unique(fold)) == {0, 1, 2, 3, 4}, np.unique(fold)
    from sklearn.model_selection import StratifiedKFold
    proj_fold = np.empty(len(yv), dtype=int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(yv)), yv)):
        proj_fold[va] = f
    report["fold_vector_agreement_with_seed42"] = float((proj_fold == fold).mean())

    w = parse_weights()
    STEP_B, STEP_A, STEP_C, STEP_D = w["STEP_B"], w["STEP_A"], w["STEP_C"], w["STEP_D"]
    STEP_Q2, STEP_E1, STEP_E2, STEP_F = w["STEP_Q2"], w["STEP_E1"], w["STEP_E2"], w["STEP_F"]

    T = {k: pd.read_csv(SHA[k][1])["is_fraud"].to_numpy(np.float64) for k in
         ("base_ours", "base_bhuv", "v15_sub", "v28_sub", "stack")}

    def rd_oof(p: Path) -> np.ndarray:
        d = pd.read_csv(p).set_index("id").loc[ids]
        return L(d.iloc[:, -1].to_numpy(np.float64))

    XO = {"x:rmlpnew": rd_oof(V15_OOF), "x:rmlpold": rd_oof(V28_OOF)}
    XT = {"x:Sold": T["stack"], "x:rmlpnew": T["v15_sub"], "x:rmlpold": T["v28_sub"]}
    XT["x:tabm"] = np.load(TABM_TE).astype(np.float64)
    XO["x:tabm"] = L(np.load(TABM_OOF).astype(np.float64))

    def member(k: str, part: str) -> np.ndarray:
        if k.startswith("s:"):
            return L(z[f"{part}_{k[2:]}"])
        if k.startswith("b:"):
            return L(np.load(BANK / f"{part}_{k[2:]}.npy"))
        if k == "wide":
            return L(np.load(WIDE_OOF if part == "oof" else WIDE_TE))
        return L(XT[k]) if part == "test" else XO[k]

    def apply(weights: dict, base: np.ndarray, part: str) -> np.ndarray:
        return (1 - sum(weights.values())) * base + sum(v * member(k, part) for k, v in weights.items())

    # ---- test-side replay of the three files without OOF ----
    K87 = [k for k in STEP_B if not k.startswith("x:")]
    n_test, n_train = len(T["stack"]), len(yv)
    A_T = np.column_stack([member(k, "test") for k in K87] + [np.ones(n_test)])
    A_O = np.column_stack([member(k, "oof") for k in K87] + [np.ones(n_train)])

    def replay(t: np.ndarray):
        coef = np.linalg.lstsq(A_T, t, rcond=None)[0]
        pred = A_T @ coef
        return A_O @ coef, float(1 - ((t - pred) ** 2).mean() / t.var())

    XO["x:Sold"], r2_stack = replay(L(T["stack"]))
    BO, r2s = {}, {}
    for b in ("base_ours", "base_bhuv"):
        BO[b], r2s[b] = replay(L(T[b]))
    report["replay_r2"] = {"stack": r2_stack, **r2s}

    D_O = XO["x:rmlpnew"] - XO["x:rmlpold"]
    TOP_O = L(np.mean([U(BO[b] + 0.4 * D_O) for b in BO], axis=0))

    def change(s: np.ndarray, base: np.ndarray):
        up = int(sum(roc_auc_score(yv[fold == f], s[fold == f]) > roc_auc_score(yv[fold == f], base[fold == f])
                     for f in range(5)))
        return 1e5 * (roc_auc_score(yv, s) - roc_auc_score(yv, base)), up

    B_O = apply(STEP_B, TOP_O, "oof")
    B15_O = TOP_O + 1.5 * (B_O - TOP_O)
    C_O = apply(STEP_C, B15_O, "oof")
    TD_O = XO["x:tabm"] - XO["x:rmlpold"]
    ST_O = L(np.mean([U(BO[b] + 0.4 * D_O + 0.15 * TD_O) for b in BO], axis=0))
    V19_O = L(B15_O + 1.5 * (C_O - B15_O)) + (ST_O - TOP_O)
    D_Ov = apply(STEP_D, V19_O, "oof")
    V20_O = L(V19_O + 2.0 * (D_Ov - V19_O)) + 0.3 * (ST_O - TOP_O)
    Q2_Ov = apply(STEP_Q2, V19_O, "oof")
    E_O = V20_O + (Q2_Ov - D_Ov) + (apply(STEP_E1, V20_O, "oof") - V20_O) + (apply(STEP_E2, V20_O, "oof") - V20_O)

    expected = {  # the author's printed values (points x1e5, folds up)
        "step B": (3.0, 4), "step A": (9.9, 5), "1.5 x step B": (2.8, 4), "step C": (10.7, 5),
        "v19": (-9.4, 1), "step D": (16.5, 5), "v20": (11.5, 4), "step E": (6.7, 4), "step F": (-8.2, 0)}
    got = {
        "step B": change(B_O, TOP_O), "step A": change(apply(STEP_A, TOP_O, "oof"), TOP_O),
        "1.5 x step B": change(B15_O, TOP_O), "step C": change(C_O, B15_O),
        "v19": change(V19_O, TOP_O), "step D": change(D_Ov, V19_O),
        "v20": change(V20_O, V19_O), "step E": change(E_O, V20_O),
        "step F": change(apply(STEP_F, E_O, "oof"), E_O)}
    for k, (val, up) in got.items():
        exp_val, exp_up = expected[k]
        report["author_checks"].append({"step": k, "ours": round(val, 2), "author": exp_val,
                                        "folds_up": up, "author_folds_up": exp_up,
                                        "matches": bool(abs(val - exp_val) <= 0.15 and up == exp_up)})
    assert all(c["matches"] for c in report["author_checks"]), report["author_checks"]

    report["oof_levels"] = {name: float(roc_auc_score(yv, vec)) for name, vec in (
        ("0.95442 base (TOP_O)", TOP_O), ("step B", B_O), ("1.5x step B", B15_O), ("step C", C_O),
        ("v19", V19_O), ("step D", D_Ov), ("v20", V20_O), ("step E", E_O))}

    # ---- compare step E with the project primary on the same rows and folds ----
    k1 = np.load(K1).astype(np.float64)
    v5 = pd.read_csv(V5_OOF).set_index("id").loc[ids].iloc[:, -1].to_numpy(np.float64)
    v28 = pd.read_csv(V28_OOF).set_index("id").loc[ids].iloc[:, -1].to_numpy(np.float64)
    primary = L(k1) + 0.15 * (L(v5) - L(v28))
    assert abs(roc_auc_score(yv, primary) - 0.9527175532) < 5e-10

    def folds(s):
        return [float(roc_auc_score(yv[fold == f], s[fold == f])) for f in range(5)]

    def compare(a, b, name):
        pa, pb = roc_auc_score(yv, a), roc_auc_score(yv, b)
        deltas = [roc_auc_score(yv[fold == f], a[fold == f]) - roc_auc_score(yv[fold == f], b[fold == f]) for f in range(5)]
        return {"candidate": name, "auc": pa, "baseline_auc": pb, "delta": pa - pb,
                "per_fold": deltas, "folds_better": int(sum(d > 0 for d in deltas)),
                "spearman": float(spearmanr(a, b).statistic)}

    report["comparisons"] = {
        "step_e_vs_primary": compare(E_O, primary, "step E OOF vs primary(K1+0.15delta)"),
        "step_e_vs_k1": compare(E_O, k1, "step E OOF vs K1"),
        "primary_folds": folds(primary), "step_e_folds": folds(E_O),
    }
    report["step_e_oof_auc"] = float(roc_auc_score(yv, E_O))
    report["primary_oof_auc"] = float(roc_auc_score(yv, primary))

    (EXP / "results").mkdir(exist_ok=True)
    np.save(EXP / "results" / "step_e_oof.npy", E_O.astype(np.float64))
    np.save(EXP / "results" / "v20_oof.npy", V20_O.astype(np.float64))
    (EXP / "results" / "chain.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
