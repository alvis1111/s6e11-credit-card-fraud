"""TabPFN quick probe: single split, n_estimators=8, gauge val AUC + time."""
import pandas as pd
import numpy as np
import time
from tabpfn import TabPFNClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

t0 = time.time()
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
CAT_COLS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
BOOL_COLS = ['is_foreign_transaction', 'is_new_merchant', 'used_vpn',
             'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']

def base_fe(df):
    df = df.copy()
    df['log_amount'] = np.log1p(df['amount_usd'])
    df['log_balance'] = np.log1p(df['account_balance_usd'])
    df['amount_balance_ratio'] = df['amount_usd'] / (df['account_balance_usd'] + 1.0)
    df['amount_x_velocity'] = df['amount_usd'] * df['velocity_score']
    df['amount_x_txn24h'] = df['amount_usd'] * df['txn_count_last_24h']
    df['risk_x_velocity'] = df['merchant_risk_score'] * df['velocity_score']
    df['risk_x_amount'] = df['merchant_risk_score'] * df['amount_usd']
    df['dist_x_velocity'] = df['distance_from_home_km'] * df['velocity_score']
    df['amount_per_txn'] = df['amount_usd'] / (df['txn_count_last_24h'] + 1.0)
    df['is_night'] = ((df['time_of_day_hour'] >= 22) | (df['time_of_day_hour'] <= 5)).astype(int)
    df['hour_x_amount'] = df['time_of_day_hour'] * df['amount_usd']
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['hour_sin'] = np.sin(2 * np.pi * df['time_of_day_hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['time_of_day_hour'] / 24)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['foreign_ip_mismatch'] = (df['is_foreign_transaction'] & df['ip_country_mismatch']).astype(int)
    df['vpn_foreign'] = (df['used_vpn'] & df['is_foreign_transaction']).astype(int)
    df['vpn_mismatch'] = (df['used_vpn'] & df['ip_country_mismatch']).astype(int)
    df['is_new_card'] = (df['card_age_months'] < 3).astype(int)
    df['balance_x_amount'] = df['account_balance_usd'] * df['amount_usd']
    df['cv_retry_x_velocity'] = df['cvv_retry_count'] * df['velocity_score']
    for c in BOOL_COLS:
        df[c] = df[c].astype(int)
    return df

train = base_fe(train); test = base_fe(test)
y = train['is_fraud'].astype(int).values
FEATURES = [c for c in train.columns if c not in ('id', 'is_fraud')]
cat_idx = [FEATURES.index(c) for c in CAT_COLS]
print(f'features {len(FEATURES)}, cat indices {cat_idx}', flush=True)

tr_idx, va_idx = train_test_split(np.arange(len(train)), test_size=0.2, stratify=y, random_state=42)
Xtr, Xva = train.iloc[tr_idx][FEATURES], train.iloc[va_idx][FEATURES]
ytr, yva = y[tr_idx], y[va_idx]
print(f'train {len(Xtr)} / valid {len(Xva)}', flush=True)

clf = TabPFNClassifier(device='cuda', n_estimators=8, random_state=42,
                       categorical_features_indices=cat_idx)
clf.fit(Xtr, ytr)
print(f'fit done {time.time()-t0:.0f}s', flush=True)
va_pred = clf.predict_proba(Xva)[:, 1]
print(f'val AUC: {roc_auc_score(yva, va_pred):.6f}   (total {time.time()-t0:.0f}s)', flush=True)
