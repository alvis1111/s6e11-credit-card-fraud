"""Reproduce the account-balance/original-label audit without model training."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(parents=True, exist_ok=True)
BALANCE = "account_balance_usd"
TARGET = "is_fraud"


def group_stats(joined, donor="original_label"):
    stats = joined.groupby(donor)[TARGET].agg(["size", "sum", "mean"])
    result = {}
    for label in (0, 1):
        if label in stats.index:
            result[f"n{label}"] = int(stats.loc[label, "size"])
            result[f"fraud{label}"] = int(stats.loc[label, "sum"])
            result[f"rate{label}"] = float(stats.loc[label, "mean"])
        else:
            result[f"n{label}"] = result[f"fraud{label}"] = 0
            result[f"rate{label}"] = None
    result["rate_difference"] = (
        result["rate1"] - result["rate0"]
        if result["rate0"] is not None and result["rate1"] is not None else None
    )
    return result


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv", usecols=["id", BALANCE, TARGET])
    test = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id", BALANCE])
    original = pd.read_csv(ROOT / "data" / "original" / "credit_card_fraud_2026.csv", usecols=[BALANCE, TARGET])

    unique_mask = ~original[BALANCE].duplicated(keep=False)
    donor_raw = original.loc[unique_mask].copy()
    exact_donor = donor_raw.rename(columns={TARGET: "original_label"})
    matched = train.merge(exact_donor, on=BALANCE, how="inner", validate="many_to_one")

    controls = []
    for shift in (0.0, 0.01, 0.02, 0.10, 1.00):
        donor = donor_raw.copy()
        donor[BALANCE] = (donor[BALANCE] + shift).round(2)
        donor = donor.loc[~donor[BALANCE].duplicated(keep=False)].rename(columns={TARGET: "original_label"})
        joined = train.merge(donor, on=BALANCE, how="inner", validate="many_to_one")
        row = {"shift": shift, **group_stats(joined)}
        row["label_echo_auc"] = (
            float(roc_auc_score(joined[TARGET], joined["original_label"]))
            if joined["original_label"].nunique() == 2 and joined[TARGET].nunique() == 2 else None
        )
        controls.append(row)

    midpoint = train["id"].median()
    halves = []
    for name, mask in (("first_half", train["id"] <= midpoint), ("second_half", train["id"] > midpoint)):
        joined = train.loc[mask].merge(exact_donor, on=BALANCE, how="inner", validate="many_to_one")
        row = {"part": name, **group_stats(joined)}
        row["label_echo_auc"] = float(roc_auc_score(joined[TARGET], joined["original_label"]))
        halves.append(row)

    original_pool = original[BALANCE].unique()
    result = {
        "rows": {"train": len(train), "test": len(test), "original": len(original)},
        "train_base_fraud_rate": float(train[TARGET].mean()),
        "original_unique_balances": int(unique_mask.sum()),
        "all_original_balance_match_rate": {
            "train": float(train[BALANCE].isin(original_pool).mean()),
            "test": float(test[BALANCE].isin(original_pool).mean()),
        },
        "unique_original_balance_match_rate": {
            "train": float(train[BALANCE].isin(exact_donor[BALANCE]).mean()),
            "test": float(test[BALANCE].isin(exact_donor[BALANCE]).mean()),
        },
        "exact": {
            **group_stats(matched),
            "label_echo_auc": float(roc_auc_score(matched[TARGET], matched["original_label"])),
            "original_label1_share": float(matched["original_label"].mean()),
        },
        "controls": controls,
        "halves": halves,
        "interpretation_limit": "Descriptive audit only. Repeated synthetic rows per balance are dependent; this is not an OOF model-gain estimate.",
    }
    (OUT / "balance_echo_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame(controls).to_csv(OUT / "balance_echo_controls.csv", index=False)
    pd.DataFrame(halves).to_csv(OUT / "balance_echo_halves.csv", index=False)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
