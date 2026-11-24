"""S6E11 tuned ensemble: light HP search (single split) + 5-fold OOF + blend weight grid search."""
import pandas as pd
import numpy as np
import time
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score

t0 = time.time()
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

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
        amt_map = grp['amount_usd'].median()
        tr[f'{c}_te'] = tr[c].map(te_map)
        tr[f'{c}_freq'] = tr[c].map(n)
        tr[f'{c}_amtmed'] = tr[c].map(amt_map)
        tr[f'{c}_amt_dev'] = tr['amount_usd'] / (tr[f'{c}_amtmed'] + 1.0)
        te[f'{c}_te'] = te[c].map(te_map)
        te[f'{c}_freq'] = te[c].map(n)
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

# ---- single-split light tuning ----
tr_idx, va_idx = train_test_split(np.arange(len(train)), test_size=0.2, stratify=y, random_state=42)
tr = train.iloc[tr_idx].copy(); va = train.iloc[va_idx].copy()
tr, va = add_encodings(tr, va, prior)
Xtr, Xva, ytr, yva = tr[FEATURES], va[FEATURES], tr['_y'].values, va['_y'].values
print('single-split tuning...', flush=True)

def eval_lgb(nl, mcs):
    p = dict(objective='binary', metric='auc', learning_rate=0.03, num_leaves=nl,
             min_child_samples=mcs, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
             reg_alpha=0.1, reg_lambda=1.0, n_jobs=-1, seed=42, verbosity=-1)
    m = lgb.train(p, lgb.Dataset(Xtr, ytr, categorical_feature=CAT_COLS), num_boost_round=6000,
                  valid_sets=[lgb.Dataset(Xva, yva, categorical_feature=CAT_COLS)],
                  callbacks=[lgb.early_stopping(300, verbose=False)])
    return roc_auc_score(yva, m.predict(Xva, num_iteration=m.best_iteration))

def eval_xgb(md, mcw):
    p = dict(objective='binary:logistic', eval_metric='auc', tree_method='hist',
             learning_rate=0.03, max_depth=md, min_child_weight=mcw, subsample=0.8,
             colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, n_jobs=-1, seed=42)
    m = xgb.train(p, xgb.DMatrix(Xtr, ytr), num_boost_round=6000,
                  evals=[(xgb.DMatrix(Xva, yva), 'va')], early_stopping_rounds=300, verbose_eval=False)
    return roc_auc_score(yva, m.predict(xgb.DMatrix(Xva), iteration_range=(0, m.best_iteration + 1)))

def eval_cat(dp, l2):
    m = CatBoostClassifier(loss_function='Logloss', eval_metric='AUC', learning_rate=0.03,
                           depth=dp, l2_leaf_reg=l2, random_seed=42, verbose=0, thread_count=-1,
                           iterations=6000, early_stopping_rounds=300)
    m.fit(Xtr, ytr, eval_set=(Xva, yva), use_best_model=True)
    return roc_auc_score(yva, m.predict_proba(Xva)[:, 1])

best = {}
for nl in [63, 127, 255]:
    for mcs in [30, 60]:
        best[('lgb', nl, mcs)] = eval_lgb(nl, mcs)
for md in [7, 9, 11]:
    for mcw in [10, 30]:
        best[('xgb', md, mcw)] = eval_xgb(md, mcw)
for dp in [6, 8, 10]:
    for l2 in [1, 3]:
        best[('cat', dp, l2)] = eval_cat(dp, l2)

bl = max((k for k in best if k[0] == 'lgb'), key=lambda k: best[k])
bx = max((k for k in best if k[0] == 'xgb'), key=lambda k: best[k])
bc = max((k for k in best if k[0] == 'cat'), key=lambda k: best[k])
print(f'tuned: lgb{bl[1:]}={best[bl]:.6f}  xgb{bx[1:]}={best[bx]:.6f}  cat{bc[1:]}={best[bc]:.6f}', flush=True)

# ---- 5-fold OOF with tuned params ----
LGB = dict(objective='binary', metric='auc', learning_rate=0.03, num_leaves=bl[1],
           min_child_samples=bl[2], subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
           reg_alpha=0.1, reg_lambda=1.0, n_jobs=-1, seed=42, verbosity=-1)
XGB = dict(objective='binary:logistic', eval_metric='auc', tree_method='hist',
           learning_rate=0.03, max_depth=bx[1], min_child_weight=bx[2], subsample=0.8,
           colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, n_jobs=-1, seed=42)
CAT = dict(loss_function='Logloss', eval_metric='AUC', learning_rate=0.03, depth=bc[1],
           l2_leaf_reg=bc[2], random_seed=42, verbose=0, thread_count=-1)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = {'lgb': np.zeros(len(train)), 'xgb': np.zeros(len(train)), 'cat': np.zeros(len(train))}
pred = {'lgb': np.zeros(len(test)), 'xgb': np.zeros(len(test)), 'cat': np.zeros(len(test))}
for fold, (i, j) in enumerate(skf.split(train, y)):
    a = train.iloc[i].copy(); b = train.iloc[j].copy()
    a, b = add_encodings(a, b, prior)
    Xa, Xb = a[FEATURES], b[FEATURES]; ya, yb = a['_y'].values, b['_y'].values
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

print()
for k in oof:
    print(f'{k} OOF: {roc_auc_score(y, oof[k]):.6f}', flush=True)

# ---- blend weight grid search on OOF (rank-normalized) ----
from scipy.stats import rankdata
R = {k: rankdata(oof[k]) / len(oof[k]) for k in oof}
best_w, best_auc = None, 0
for w1 in np.arange(0, 1.01, 0.05):
    for w2 in np.arange(0, 1.01 - w1, 0.05):
        w3 = 1 - w1 - w2
        b = w1 * R['lgb'] + w2 * R['xgb'] + w3 * R['cat']
        a = roc_auc_score(y, b)
        if a > best_auc:
            best_auc, best_w = a, (w1, w2, w3)
print(f'blend best weights lgb/xgb/cat = {best_w}  OOF AUC = {best_auc:.6f}', flush=True)

Rp = {k: rankdata(pred[k]) / len(pred[k]) for k in pred}
sub = best_w[0] * Rp['lgb'] + best_w[1] * Rp['xgb'] + best_w[2] * Rp['cat']
pd.DataFrame({'id': test['id'], 'is_fraud': sub}).to_csv('submission.csv', index=False)
print(f'saved submission.csv (elapsed {time.time()-t0:.0f}s)', flush=True)
