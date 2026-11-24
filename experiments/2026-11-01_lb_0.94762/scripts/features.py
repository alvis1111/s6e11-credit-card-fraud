import numpy as np
import pandas as pd
CAT_COLS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
SMOOTH = 20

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
    return df

def add_encodings(tr, te, prior):
    tr = tr.copy()
    te = te.copy()
    for c in CAT_COLS:
        grp = tr.groupby(c)
        s = grp['_y'].sum()
        n = grp['_y'].count()
        te_map = (s + prior * SMOOTH) / (n + SMOOTH)
        amt_map = grp['amount_usd'].median()
        tr[f'{c}_te'] = tr[c].map(te_map)
        tr[f'{c}_freq'] = tr[c].map(n)
        tr[f'{c}_amtmed'] = tr[c].map(amt_map)
        tr[f'{c}_amt_dev'] = tr['amount_usd'] / (tr[f'{c}_amtmed'] + 1.0)
        te[f'{c}_te'] = te[c].map(te_map)
        te[f'{c}_freq'] = te[c].map(n)
        te[f'{c}_amtmed'] = te[c].map(amt_map)
        te[f'{c}_amt_dev'] = te['amount_usd'] / (te[f'{c}_amtmed'] + 1.0)
    return (tr, te)
