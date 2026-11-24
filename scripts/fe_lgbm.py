"""S6E11 improved: OOF target encoding + fraud feature engineering + LightGBM 5-fold."""
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import time

t0 = time.time()
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
print(f'loaded: train {train.shape}, test {test.shape}', flush=True)

CAT_COLS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
SMOOTH = 20

ENC_COLS = []
for c in CAT_COLS:
    ENC_COLS += [f'{c}_te', f'{c}_freq', f'{c}_amtmed', f'{c}_amt_dev']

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
    df['foreign_ip_mismatch'] = (df['is_foreign_transaction'] & df['ip_country_mismatch']).astype(int)
    df['vpn_foreign'] = (df['used_vpn'] & df['is_foreign_transaction']).astype(int)
    df['vpn_mismatch'] = (df['used_vpn'] & df['ip_country_mismatch']).astype(int)
    df['is_new_card'] = (df['card_age_months'] < 3).astype(int)
    df['balance_x_amount'] = df['account_balance_usd'] * df['amount_usd']
    df['cv_retry_x_velocity'] = df['cvv_retry_count'] * df['velocity_score']
    return df

def add_encodings(tr, te, prior):
    """Add target/freq/amount-median encodings to tr & te, stats computed on tr only."""
    tr = tr.copy(); te = te.copy()
    for c in CAT_COLS:
        grp = tr.groupby(c)
        s = grp['_y'].sum(); n = grp['_y'].count()
        te_map = (s + prior * SMOOTH) / (n + SMOOTH)
        freq_map = n
        amt_map = grp['amount_usd'].median()
        tr[f'{c}_te'] = tr[c].map(te_map)
        tr[f'{c}_freq'] = tr[c].map(freq_map)
        tr[f'{c}_amtmed'] = tr[c].map(amt_map)
        tr[f'{c}_amt_dev'] = tr['amount_usd'] / (tr[f'{c}_amtmed'] + 1.0)
        te[f'{c}_te'] = te[c].map(te_map)
        te[f'{c}_freq'] = te[c].map(freq_map)
        te[f'{c}_amtmed'] = te[c].map(amt_map)
        te[f'{c}_amt_dev'] = te['amount_usd'] / (te[f'{c}_amtmed'] + 1.0)
    return tr, te

# base features + factorize categoricals (consistent train/test)
train = base_fe(train); test = base_fe(test)
for c in CAT_COLS:
    codes, _ = pd.factorize(pd.concat([train[c], test[c]], axis=0))
    train[c] = codes[:len(train)]; test[c] = codes[len(train):]

y = train['is_fraud'].values
train['_y'] = y
prior = y.mean()

# global encodings for test (full-train stats)
_, test = add_encodings(train, test, prior)

FEATURES = [c for c in train.columns if c not in ('id', 'is_fraud', '_y')] + ENC_COLS
print(f'features: {len(FEATURES)}', flush=True)

params = dict(objective='binary', metric='auc', boosting='gbdt',
              learning_rate=0.05, num_leaves=127, min_child_samples=60,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              reg_alpha=0.1, reg_lambda=1.0, n_jobs=-1, seed=42, verbosity=-1)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(train)); pred = np.zeros(len(test))
for fold, (tr_idx, va_idx) in enumerate(skf.split(train, y)):
    tr = train.iloc[tr_idx].copy(); va = train.iloc[va_idx].copy()
    tr, va = add_encodings(tr, va, prior)  # OOF: stats on tr only
    Xtr, Xva = tr[FEATURES], va[FEATURES]
    ytr, yva = tr['_y'].values, va['_y'].values
    dtrain = lgb.Dataset(Xtr, ytr, categorical_feature=CAT_COLS)
    dvalid = lgb.Dataset(Xva, yva, categorical_feature=CAT_COLS)
    model = lgb.train(params, dtrain, num_boost_round=4000, valid_sets=[dvalid],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
    oof[va_idx] = model.predict(Xva, num_iteration=model.best_iteration)
    pred += model.predict(test[FEATURES], num_iteration=model.best_iteration) / skf.n_splits
    print(f'fold {fold}: AUC {roc_auc_score(yva, oof[va_idx]):.6f}  best_iter {model.best_iteration}', flush=True)

print(f'\nOOF AUC: {roc_auc_score(y, oof):.6f}   (elapsed {time.time()-t0:.0f}s)', flush=True)
pd.DataFrame({'id': test['id'], 'is_fraud': pred}).to_csv('submission.csv', index=False)
print('saved submission.csv', flush=True)
