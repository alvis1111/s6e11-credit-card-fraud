"""S6E11 RealMLP: PyTabKit RealMLP_TD_Classifier with n_cv=5 OOF, native categorical handling."""
import pandas as pd
import numpy as np
import time
from sklearn.metrics import roc_auc_score
from pytabkit import RealMLP_TD_Classifier

t0 = time.time()
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
print(f'loaded: train {train.shape}, test {test.shape}', flush=True)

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
y = train['is_fraud'].values
FEATURES = [c for c in train.columns if c not in ('id', 'is_fraud')]
print(f'features: {len(FEATURES)} (categoricals left as strings for PyTabKit)', flush=True)

model = RealMLP_TD_Classifier(device='cuda', n_cv=5, n_repeats=1, verbosity=2)
model.fit(train[FEATURES], y)
oof = model.predict_proba(train[FEATURES])[:, 1]
test_pred = model.predict_proba(test[FEATURES])[:, 1]

print(f'\nRealMLP OOF AUC: {roc_auc_score(y, oof):.6f}   (elapsed {time.time()-t0:.0f}s)', flush=True)
np.save('realmlp_oof.npy', oof)
np.save('realmlp_test.npy', test_pred)
print('saved realmlp_oof.npy / realmlp_test.npy', flush=True)
