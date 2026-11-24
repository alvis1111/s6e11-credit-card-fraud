"""Reproduce areebbb's "Bold, Then Bolder" submission (LB 0.95388) byte for byte.

The notebook publishes OUT_SHA, so a byte match is a strict correctness check: same
inputs, same formula, same file. The recipe is a fixed weighted mix over
  * the public 0.95370 anchor and 16 public streams (Aman's q17 bundle),
  * 45 members of goodpjw2008's 70-model OOF bank (test columns, hash-checked),
  * Part 12's wide LM stack test array,
with a base move of 0.06 from the frozen megayak LM towards the five-fold seed-7 LM.

Nothing is tuned here: the weights and hashes are copied verbatim from the notebook's
code block (parsed out of sources/areeb_095388_code.py, so nothing is retyped by hand).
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
ROOT = EXP.parents[1]
CODE = EXP / "sources" / "areeb_095388_code.py"
BANK = ROOT / "experiments" / "2026-11-13_fusion_layer_ablation" / "data"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rank_frac(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return (rankdata(v) - 0.5) / len(v)


def logit_rank(v) -> np.ndarray:
    return logit(rank_frac(v))


def main() -> None:
    # constants straight from the notebook source, no retyping
    text = CODE.read_text(encoding="utf-8")
    ns: dict = {}
    exec(text.split("INPUT = Path")[0], ns)
    EXPECTED, BANK_SHA, WEIGHTS, OUT_SHA = ns["EXPECTED"], ns["BANK_SHA"], ns["WEIGHTS"], ns["OUT_SHA"]

    # resolve the four primary inputs locally and check their hashes
    paths = {
        "bundle": (EXP / "data" / "bundle" / "rank1_q17_streams.npz", EXPECTED["bundle"][1]),
        "wide": (ROOT / "experiments" / "2026-11-11_part12_wide_lm" / "data" / "wide_lm_stack_test.npy", EXPECTED["wide"][1]),
        "lm7": (EXP / "data" / "lm7" / "lm7_test_5fold.npy", EXPECTED["lm7"][1]),
        "lm": (EXP / "data" / "lm7" / "megalm_test_sha3168.npy", EXPECTED["lm"][1]),
    }
    checked = {}
    for key, (path, digest) in paths.items():
        got = sha256(path)
        assert got == digest, f"{key}: {got} != {digest}"
        checked[key] = {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": got}

    # every bank member the recipe touches must exist and match its published hash
    bank_checked = 0
    for name, digest in BANK_SHA.items():
        p = BANK / f"test_{name}.npy"
        assert p.exists(), p
        got = sha256(p)
        assert got == digest, f"{name}: {got} != {digest}"
        bank_checked += 1

    Z = np.load(paths["bundle"][0], allow_pickle=False)
    WIDE = logit_rank(np.load(paths["wide"][0]))

    def member(key: str) -> np.ndarray:
        if key.startswith("s:"):
            return logit_rank(Z["test_" + key[2:]])
        if key.startswith("b:"):
            return logit_rank(np.load(BANK / f"test_{key[2:]}.npy"))
        return WIDE

    sample = pd.read_csv(ROOT / "data" / "sample_submission.csv")
    AT = logit_rank(Z["test_anchor_095370"])
    assert len(AT) == len(sample)

    U0 = rank_frac(AT + 0.06 * (logit_rank(np.load(paths["lm7"][0])) - logit_rank(np.load(paths["lm"][0]))))
    score = (1 - sum(WEIGHTS.values())) * logit(U0) + sum(w * member(k) for k, w in WEIGHTS.items())

    out = EXP / "results" / "submission_candidate_areeb_095388.csv"
    sample[["id"]].assign(is_fraud=rank_frac(score)).to_csv(out, index=False, lineterminator="\n")
    got = sha256(out)

    res = {
        "source_notebook": "areebbb/s6e11-bold-then-bolder-lb-0-95388",
        "author_reported_public_lb": 0.95388,
        "author_out_sha256": OUT_SHA,
        "reproduced_sha256": got,
        "byte_identical": got == OUT_SHA,
        "members_in_recipe": len(WEIGHTS),
        "weights_sum": float(sum(WEIGHTS.values())),
        "bank_members_verified": bank_checked,
        "primary_inputs": checked,
        "corr_with_anchor_095370": float(np.corrcoef(rankdata(score), rankdata(AT))[0, 1]),
        "rows": int(len(sample)),
        "candidate": str(out.relative_to(ROOT)).replace("\\", "/"),
    }
    (EXP / "results" / "reproduce_095388.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print("\nBYTE MATCH" if got == OUT_SHA else "\nMISMATCH")


if __name__ == "__main__":
    main()
