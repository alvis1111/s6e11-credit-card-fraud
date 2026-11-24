"""S6E11 feature upgrade: sklearn TargetEncoder(cv=5, all cols incl. binned numeric) + route profile + freq formula."""
import pandas as pd
import numpy as np
import time
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

t0 = time.time()
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
CAT_COLS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
BOOL_COLS = ['is_foreign_transaction', 'is_new_merchant', 'used_vpn',
             'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']
NUM_COLS = ['amount_usd', 'hours_since_last_txn', 'txn_count_last_24h', 'distance_from_home_km',
            'card_age_months', 'customer_age', 'account_balance_usd', 'cvv_retry_count',
            'velocity_score', 'merchant_risk_score', 'prior_disputes']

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
n_rows = len(train)

# ---- binned numeric columns (deciles) for TE ----
for c in NUM_COLS:
    comb = pd.concat([train[c], test[c]], axis=0)
    bins = pd.qcut(comb.rank(method='first'), 10, labels=False, duplicates='drop')
    train[f'{c}_bin'] = bins[:len(train)].astype(int)
    test[f'{c}_bin'] = bins[len(train):].astype(int)

# ---- category combinations ----
def combo_enc(tr, te, cols):
    name = '_'.join(cols)
    s = pd.concat([tr[cols[0]].astype(str), te[cols[0]].astype(str)], axis=0)
    for c in cols[1:]:
        s = s + '_' + pd.concat([tr[c].astype(str), te[c].astype(str)], axis=0)
    codes, _ = pd.factorize(s)
    tr[f'{name}_combo'] = codes[:len(tr)].astype(int)
    te[f'{name}_combo'] = codes[len(tr):].astype(int)
    return tr, te
for combo in [('merchant_category', 'card_type'), ('merchant_category', 'auth_method'),
              ('card_type', 'auth_method'), ('merchant_category', 'channel')]:
    train, test = combo_enc(train, test, combo)

# ---- route profile: per-category stats + residuals of key numerics ----
profile_cols = ['amount_usd', 'velocity_score', 'merchant_risk_score', 'account_balance_usd',
                'distance_from_home_km', 'txn_count_last_24h']
for cat in ['merchant_category', 'card_type']:
    grp = train.groupby(cat)
    for pc in profile_cols:
        mean = grp[pc].transform('mean')
        std = grp[pc].transform('std').fillna(0)
        train[f'{cat}_{pc}_resid'] = (train[pc] - mean) / (std + 1.0)
        # test: use train-fit group stats
        mean_map = grp[pc].mean(); std_map = grp[pc].std().fillna(0)
        test[f'{cat}_{pc}_resid'] = (test[pc] - test[cat].map(mean_map)) / (test[cat].map(std_map) + 1.0)

# ---- frequency encoding (S6E10 formula) ----
for c in CAT_COLS + [f'{c}_bin' for c in NUM_COLS]:
    cnt = train[c].value_counts()
    train[f'{c}_freq'] = np.log1p(1e6 * train[c].map(cnt) / n_rows)
    test[f'{c}_freq'] = np.log1p(1e6 * test[c].map(cnt).fillna(0) / n_rows)

# ---- sklearn TargetEncoder (smooth=auto, cv=5) on all categorical-ish cols ----
te_cols = CAT_COLS + [f'{c}_bin' for c in NUM_COLS] + \
          [f'{c}_combo' for c in ['merchant_category_card_type', 'merchant_category_auth_method',
                                  'card_type_auth_method', 'merchant_category_channel']]
for c in te_cols:
    train[c] = train[c].astype(str)
    test[c] = test[c].astype(str)
te = TargetEncoder(smooth='auto', cv=5, random_state=42)
te.fit(train[te_cols], y)
train_te = te.transform(train[te_cols])
test_te = te.transform(test[te_cols])
for i, c in enumerate(te_cols):
    train[f'{c}_te'] = train_te[:, i]
    test[f'{c}_te'] = test_te[:, i]

# factorize original categoricals for tree categorical features
for c in CAT_COLS:
    codes, _ = pd.factorize(pd.concat([train[c], test[c]], axis=0))
    train[c] = codes[:len(train)]; test[c] = codes[len(train):]

FEATURES = [c for c in train.columns if c not in ('id', 'is_fraud', '_y')
            and c not in [f'{c}_bin' for c in NUM_COLS]
            and not c.endswith('_combo')]  # drop raw bin ints + string combo cols, keep their te/freq
print(f'features: {len(FEATURES)}', flush=True)

LGB = dict(objective='binary', metric='auc', learning_rate=0.03, num_leaves=63,
           min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
           reg_alpha=0.1, reg_lambda=1.0, n_jobs=-1, seed=42, verbosity=-1)
XGB = dict(objective='binary:logistic', eval_metric='auc', tree_method='hist',
           learning_rate=0.03, max_depth=7, min_child_weight=30, subsample=0.8,
           colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, n_jobs=-1, seed=42)
CAT = dict(loss_function='Logloss', eval_metric='AUC', learning_rate=0.03, depth=6,
           l2_leaf_reg=3.0, random_seed=42, verbose=0, thread_count=-1)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = {'lgb': np.zeros(len(train)), 'xgb': np.zeros(len(train)), 'cat': np.zeros(len(train))}
pred = {'lgb': np.zeros(len(test)), 'xgb': np.zeros(len(test)), 'cat': np.zeros(len(test))}
for fold, (i, j) in enumerate(skf.split(train, y)):
    Xa, Xb = train.iloc[i][FEATURES], train.iloc[j][FEATURES]
    ya, yb = y[i], y[j]
    m = lgb.train(LGB, lgb.Dataset(Xa, ya, categorical_feature=CAT_COLS), num_boost_round=6000,
                  valid_sets=[lgb.Dataset(Xb, yb, categorical_feature=CAT_COLS)],
                  callbacks=[lgb.early_stopping(300, verbose=False)])
    oof['lgb'][j] = m.predict(Xb, num_iteration=m.best_iteration)
    pred['lgb'] += m.predict(test[FEATURES], num_iteration=m.best_iteration) / 5
    mx = xgb.train(XGB, xgb.DMatrix(Xa, ya), num_boost_round=6000,
                   evals=[(xgb.DMatrix(Xb, yb), 'va')], early_stopping_rounds=300, verbose_eval=False)
    oof['xgb'][j] = mx.predict(xgb.DMatrix(Xb), iteration_range=(0, mx.best_iteration + 1))
    pred['xgb'] += mx.predict(xgb.DMatrix(test[FEATURES]), iteration_range=(0, mx.best_iteration + 1)) / 5
    mc = CatBoostClassifier(**CAT, iterations=6000, early_stopping_rounds=300)
    mc.fit(Xa, ya, eval_set=(Xb, yb), use_best_model=True)
    oof['cat'][j] = mc.predict_proba(Xb)[:, 1]
    pred['cat'] += mc.predict_proba(test[FEATURES])[:, 1] / 5
    print(f'fold {fold}: lgb {roc_auc_score(yb, oof["lgb"][j]):.6f} xgb {roc_auc_score(yb, oof["xgb"][j]):.6f} cat {roc_auc_score(yb, oof["cat"][j]):.6f}', flush=True)
    np.savez('upgrade_oof.npz', lgb=oof['lgb'], xgb=oof['xgb'], cat=oof['cat'])
    np.savez('upgrade_pred.npz', lgb=pred['lgb'], xgb=pred['xgb'], cat=pred['cat'])

print()
for k in oof:
    print(f'{k} OOF: {roc_auc_score(y, oof[k]):.6f}', flush=True)
R = {k: rankdata(oof[k]) / len(oof[k]) for k in oof}
best_w, best_auc = None, 0
for w1 in np.arange(0, 1.01, 0.05):
    for w2 in np.arange(0, 1.01 - w1, 0.05):
        w3 = 1 - w1 - w2
        a = roc_auc_score(y, w1 * R['lgb'] + w2 * R['xgb'] + w3 * R['cat'])
        if a > best_auc:
            best_auc, best_w = a, (w1, w2, w3)
print(f'blend weights lgb/xgb/cat = {best_w}  OOF = {best_auc:.6f}', flush=True)
Rp = {k: rankdata(pred[k]) / len(pred[k]) for k in pred}
sub = best_w[0] * Rp['lgb'] + best_w[1] * Rp['xgb'] + best_w[2] * Rp['cat']
pd.DataFrame({'id': test['id'], 'is_fraud': sub}).to_csv('submission.csv', index=False)
print(f'saved submission.csv (elapsed {time.time()-t0:.0f}s)', flush=True)
