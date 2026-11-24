"""S6E11 ensemble: LightGBM + XGBoost + CatBoost, OOF target encoding, 5-fold OOF blend."""
import pandas as pd
import numpy as np
import time
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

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

train = base_fe(train); test = base_fe(test)
for c in CAT_COLS:
    codes, _ = pd.factorize(pd.concat([train[c], test[c]], axis=0))
    train[c] = codes[:len(train)]; test[c] = codes[len(train):]

y = train['is_fraud'].values
train['_y'] = y
prior = y.mean()
_, test = add_encodings(train, test, prior)

FEATURES = [c for c in train.columns if c not in ('id', 'is_fraud', '_y')] + ENC_COLS
print(f'features: {len(FEATURES)}', flush=True)

LGB = dict(objective='binary', metric='auc', learning_rate=0.05, num_leaves=127,
           min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
           reg_alpha=0.1, reg_lambda=1.0, n_jobs=-1, seed=42, verbosity=-1)
XGB = dict(objective='binary:logistic', eval_metric='auc', tree_method='hist',
           learning_rate=0.05, max_depth=9, min_child_weight=30, subsample=0.8,
           colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, n_jobs=-1, seed=42)
CAT = dict(loss_function='Logloss', eval_metric='AUC', learning_rate=0.05, depth=8,
           l2_leaf_reg=3.0, random_seed=42, verbose=0, thread_count=-1)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = {'lgb': np.zeros(len(train)), 'xgb': np.zeros(len(train)), 'cat': np.zeros(len(train))}
pred = {'lgb': np.zeros(len(test)), 'xgb': np.zeros(len(test)), 'cat': np.zeros(len(test))}

for fold, (tr_idx, va_idx) in enumerate(skf.split(train, y)):
    tr = train.iloc[tr_idx].copy(); va = train.iloc[va_idx].copy()
    tr, va = add_encodings(tr, va, prior)
    Xtr, Xva = tr[FEATURES], va[FEATURES]
    ytr, yva = tr['_y'].values, va['_y'].values

    # LightGBM (native categorical)
    m = lgb.train(LGB, lgb.Dataset(Xtr, ytr, categorical_feature=CAT_COLS),
                  num_boost_round=4000, valid_sets=[lgb.Dataset(Xva, yva, categorical_feature=CAT_COLS)],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    oof['lgb'][va_idx] = m.predict(Xva, num_iteration=m.best_iteration)
    pred['lgb'] += m.predict(test[FEATURES], num_iteration=m.best_iteration) / 5

    # XGBoost (numeric categoricals)
    dtr = xgb.DMatrix(Xtr, ytr); dva = xgb.DMatrix(Xva, yva)
    mx = xgb.train(XGB, dtr, num_boost_round=4000, evals=[(dva, 'va')],
                   early_stopping_rounds=200, verbose_eval=False)
    oof['xgb'][va_idx] = mx.predict(dva, iteration_range=(0, mx.best_iteration + 1))
    pred['xgb'] += mx.predict(xgb.DMatrix(test[FEATURES]), iteration_range=(0, mx.best_iteration + 1)) / 5

    # CatBoost (numeric categoricals)
    mc = CatBoostClassifier(**CAT, iterations=4000, early_stopping_rounds=200)
    mc.fit(Xtr, ytr, eval_set=(Xva, yva), use_best_model=True)
    oof['cat'][va_idx] = mc.predict_proba(Xva)[:, 1]
    pred['cat'] += mc.predict_proba(test[FEATURES])[:, 1] / 5

    print(f'fold {fold}: lgb {roc_auc_score(yva, oof["lgb"][va_idx]):.6f}  '
          f'xgb {roc_auc_score(yva, oof["xgb"][va_idx]):.6f}  '
          f'cat {roc_auc_score(yva, oof["cat"][va_idx]):.6f}', flush=True)

print()
for name in oof:
    print(f'{name} OOF AUC: {roc_auc_score(y, oof[name]):.6f}', flush=True)

# blend: rank-normalized average + simple average comparison
from scipy.stats import rankdata
blend_simple = (oof['lgb'] + oof['xgb'] + oof['cat']) / 3
blend_rank = np.mean([rankdata(oof[k]) / len(oof[k]) for k in oof], axis=0)
print(f'blend simple OOF AUC: {roc_auc_score(y, blend_simple):.6f}', flush=True)
print(f'blend rank OOF AUC:   {roc_auc_score(y, blend_rank):.6f}', flush=True)
print(f'(elapsed {time.time()-t0:.0f}s)', flush=True)

# submit rank blend (more robust to probability-scale differences)
sub_blend = np.mean([rankdata(pred[k]) / len(pred[k]) for k in pred], axis=0)
pd.DataFrame({'id': test['id'], 'is_fraud': sub_blend}).to_csv('submission.csv', index=False)
print('saved submission.csv (rank blend)', flush=True)
