"""Tokenise the raw CSV text of S6E11 into per-field character arrays (2026-11-18 pilot).

Numeric fields are read as strings and kept exactly as written in the file: integer digits,
the decimal point, and the up-to-two fraction digits, in position. Nothing is parsed to float.

Output: data/digit_tokens.npz + data/digit_tokens.json (hashes, shapes, vocab).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "playground-series-s6e11"
OUT = EXP / "data"

NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
       "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
       "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
        "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
MAXLEN = 8
PAD, DOT = 0, 11


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode_chars(frame: pd.DataFrame) -> np.ndarray:
    n = len(frame)
    out = np.zeros((n, len(NUM), MAXLEN), dtype=np.int8)
    lut = np.zeros(128, dtype=np.int8)
    for d in range(10):
        lut[ord(str(d))] = d + 1
    lut[ord(".")] = DOT
    for j, col in enumerate(NUM):
        strings = frame[col].fillna("").astype(str).to_numpy()
        lens = np.fromiter((len(s) for s in strings), dtype=np.int64, count=n)
        assert lens.max() <= MAXLEN, (col, lens.max())
        buf = np.frombuffer("".join(strings).encode("ascii"), dtype=np.uint8)
        codes = lut[buf]
        assert (codes > 0).all(), f"unexpected character in {col}"
        offsets = np.concatenate(([0], np.cumsum(lens)[:-1]))
        rows = np.repeat(np.arange(n), lens)
        pos = np.arange(len(buf)) - np.repeat(offsets, lens)
        out[rows, j, pos] = codes
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta: dict = {"fields": {"num": NUM, "cat": CAT, "bool": BOOL}, "maxlen": MAXLEN,
                  "vocab": {"pad": PAD, "dot": DOT, "digits": "1-10"}, "inputs": {}}
    for split in ("train", "test"):
        src = DATA / f"{split}.csv"
        meta["inputs"][f"{split}.csv"] = {"sha256": sha256(src), "bytes": src.stat().st_size}
        frame = pd.read_csv(src, dtype="string")
        ids = frame["id"].astype("int64").to_numpy()
        chars = encode_chars(frame)
        cat = np.zeros((len(frame), len(CAT)), dtype=np.int16)
        cat_sizes = []
        for j, col in enumerate(CAT):
            values = sorted(frame[col].dropna().unique().tolist())
            mapping = {v: i + 1 for i, v in enumerate(values)}
            cat[:, j] = frame[col].map(mapping).fillna(0).astype("int16").to_numpy()
            cat_sizes.append(len(values) + 1)
            meta.setdefault("categories", {})[col] = values
        bools = np.stack([(frame[col].astype(str) == "True").to_numpy() for col in BOOL], axis=1).astype(np.int8)
        payload = {"ids": ids, "chars": chars, "cat": cat, "bool": bools}
        if split == "train":
            payload["y"] = frame["is_fraud"].astype(np.float32).to_numpy()
        np.savez_compressed(OUT / f"{split}_tokens.npz", **payload)
        meta.setdefault("splits", {})[split] = {
            "rows": int(len(frame)), "cat_sizes": cat_sizes,
            "sha256": sha256(OUT / f"{split}_tokens.npz"),
            "file_bytes": (OUT / f"{split}_tokens.npz").stat().st_size}
        print(json.dumps(meta["splits"][split]), flush=True)
    (OUT / "digit_tokens.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT / "digit_tokens.json")


if __name__ == "__main__":
    main()
