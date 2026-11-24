"""Fold-local adaptation of the fixed public RealMLP feature recipe."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer

BIN_CONFIG = {
    "amount_usd": [500, 50],
    "account_balance_usd": [400, 40],
    "velocity_score": [100, 10],
    "merchant_risk_score": [100, 10],
}
COMBOS = [
    ("merchant_category", "channel"),
    ("card_type", "auth_method"),
    ("merchant_category", "card_type"),
    ("channel", "device_type"),
]
ROUND_COLS = {"amount_usd", "account_balance_usd", "velocity_score"}


def feature_engineering(df, *, fit, state, num_cols):
    df = df.copy()
    df["_amount_per_txn"] = (df["amount_usd"] / (df["txn_count_last_24h"] + 1)).astype("float32")
    df["_amount_to_balance"] = (df["amount_usd"] / (df["account_balance_usd"] + 1e-6)).astype("float32")
    df["_risk_x_velocity"] = (df["merchant_risk_score"] * df["velocity_score"]).astype("float32")
    df["_dispute_per_card_age"] = (df["prior_disputes"] / (df["card_age_months"] + 1)).astype("float32")
    df["_amount_sq"] = (df["amount_usd"] ** 2).astype("float32")
    df["is_high_amount_"] = (df["amount_usd"] >= 200).astype("category")

    df["amount_usd_d-3_"] = ((df["amount_usd"] * 10**-3) % 10).astype("int8").astype("category")
    df["_amount_usd_decimal"] = (df["amount_usd"] % 1).round(2).astype("float32")
    df["_amount_mod100"] = (np.floor(df["amount_usd"]) % 100).astype("float32")
    df["_amount_mod1000"] = (np.floor(df["amount_usd"]) % 1000).astype("float32")
    df["amount_is_multiple_10_"] = (np.floor(df["amount_usd"]) % 10 == 0).astype("category")

    for col, bins_list in BIN_CONFIG.items():
        for n_bins in bins_list:
            for strategy in ("quantile", "kmeans"):
                name = f"{col}_{n_bins}_{strategy}_bin_"
                if fit:
                    kb = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy=strategy, subsample=None)
                    codes = kb.fit_transform(df[[col]]).ravel().astype("int32")
                    state[name] = kb
                else:
                    codes = state[name].transform(df[[col]]).ravel().astype("int32")
                df[name] = pd.Series(codes, index=df.index).astype("category")

    for col in num_cols:
        name = f"{col}_cat_"
        if fit:
            round_flag = col in ROUND_COLS
            series = df[col].round(0) if round_flag else df[col]
            codes, uniques = series.factorize()
            state[col] = {"uniques": uniques, "round_flag": round_flag}
        else:
            round_flag = state[col]["round_flag"]
            uniques = state[col]["uniques"]
            series = df[col].round(0) if round_flag else df[col]
            code_map = {cat: i for i, cat in enumerate(uniques)}
            codes = series.map(code_map).fillna(-1).astype("int32")
        df[name] = pd.Series(np.asarray(codes), index=df.index).astype("category")

    combo_names = []
    for left, right in COMBOS:
        name = f"{left}_{right}_"
        combo_names.append(name)
        series = df[left].astype(str) + "_" + df[right].astype(str)
        if fit:
            codes, uniques = series.factorize()
            state[name] = uniques
        else:
            code_map = {cat: i for i, cat in enumerate(state[name])}
            codes = series.map(code_map).fillna(-1).astype("int32")
        df[name] = pd.Series(np.asarray(codes), index=df.index).astype("category")
    return df, combo_names
