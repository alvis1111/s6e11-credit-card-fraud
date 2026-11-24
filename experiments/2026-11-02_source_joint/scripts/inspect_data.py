"""Inspect original-data schema, labels, categorical coverage, and exact duplicates."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(parents=True, exist_ok=True)
train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
source = pd.read_csv(ROOT / "data" / "original" / "credit_card_fraud_2026.csv").drop(columns=["transaction_id"])
features = [c for c in train.columns if c not in ("id", "is_fraud")]
assert set(source.columns) == set(features + ["is_fraud"])
source = source[features + ["is_fraud"]]
assert list(test.columns) == ["id"] + features
assert not source.isna().any().any()
source_unique = source[features].drop_duplicates()
train_unique = train[features].drop_duplicates()
overlap = source_unique.merge(train[features + ["is_fraud"]], on=features, how="inner", suffixes=("_source", "_train"))
test_overlap = source_unique.merge(test[features], on=features, how="inner")
cat = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
report = {
    "source_rows": len(source),
    "source_fraud_rows": int(source["is_fraud"].sum()),
    "source_fraud_rate": float(source["is_fraud"].mean()),
    "source_duplicate_feature_rows": int(source.duplicated(features).sum()),
    "train_duplicate_feature_rows": int(train.duplicated(features).sum()),
    "source_train_exact_feature_matches": len(overlap),
    "source_train_label_conflicts": int((overlap["is_fraud_source"] != overlap["is_fraud_train"]).sum()) if len(overlap) else 0,
    "source_test_exact_feature_matches": len(test_overlap),
    "categorical_levels": {
        c: {
            "source": sorted(source[c].astype(str).unique().tolist()),
            "unseen_in_competition_train": sorted(set(source[c].astype(str)) - set(train[c].astype(str))),
        } for c in cat
    },
}
(OUT / "data_inspection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2), flush=True)
