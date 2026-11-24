"""Continuation: seed-ensemble + isolate the xgb_raw win (native cat / raw feat / depth)."""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent.parent  # s6e11-credit-card-fraud
DATA = ROOT / 'data'
PREV_RUNS = ROOT / 'experiments' / '2026-11-01_lb_0.94762' / 'runs'
OUT = Path(__file__).resolve().parent.parent / 'runs'
OUT.mkdir(parents=True, exist_ok=True)

CAT_COLS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
SMOOTH = 20
ENC_COLS = [f'{c}_{s}' for c in CAT_COLS for s in ['te', 'freq', 'amtmed', 'amt_dev']]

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
    tr, te = tr.copy(), te.copy()
    for c in CAT_COLS:
        grp = tr.groupby(c)
        s = grp['_y'].sum(); n = grp['_y'].count()
        te_map = (s + prior * SMOOTH) / (n + SMOOTH)
        amt_map = grp['amount_usd'].median()
        tr[f'{c}_te'] = tr[c].map(te_map); tr[f'{c}_freq'] = tr[c].map(n)
        tr[f'{c}_amtmed'] = tr[c].map(amt_map); tr[f'{c}_amt_dev'] = tr['amount_usd'] / (tr[f'{c}_amtmed'] + 1.0)
        te[f'{c}_te'] = te[c].map(te_map); te[f'{c}_freq'] = te[c].map(n)
        te[f'{c}_amtmed'] = te[c].map(amt_map); te[f'{c}_amt_dev'] = te['amount_usd'] / (te[f'{c}_amtmed'] + 1.0)
    return tr, te

t0 = time.time()
raw = pd.read_csv(DATA / 'train.csv'); test_raw = pd.read_csv(DATA / 'test.csv')
y = raw.is_fraud.to_numpy()
train = base_fe(raw); test = base_fe(test_raw)
for c in CAT_COLS:
    codes, _ = pd.factorize(pd.concat([train[c], test[c]]))
    train[c] = codes[:len(train)]; test[c] = codes[len(train):]
train['_y'] = y

raw_features = [c for c in raw if c not in ('id', 'is_fraud')]
plain_features = [c for c in train if c not in ('id', 'is_fraud', '_y')]
fe_features = plain_features + ENC_COLS

splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(train, y))
fold_id = np.empty(len(train), dtype=np.int8)
for f, (_, j) in enumerate(splits):
    fold_id[j] = f

# variants: (name, feature_set, depth, seed)
VARIANTS = [
    ('xgb_raw_s42', 'raw', 4, 42),
    ('xgb_raw_s2026', 'raw', 4, 2026),
    ('xgb_raw_s777', 'raw', 4, 777),
    ('xgb_raw_d3', 'raw', 3, 42),
    ('xgb_raw_d5', 'raw', 5, 42),
    ('xgb_plain_native', 'plain', 4, 42),
    ('xgb_fe_native', 'fe', 4, 42),
]

results = {}
oof_all = {}
pred_all = {}
for name, fset, depth, seed in VARIANTS:
    oof = np.zeros(len(train)); pred = np.zeros(len(test))
    for fold, (i, j) in enumerate(splits):
        a = train.iloc[i].copy(); b = train.iloc[j].copy()
        a, b = add_encodings(a, b, y.mean())
        _, fold_test = add_encodings(train.iloc[i], test, y.mean())
        if fset == 'raw':
            sel = raw_features; xa, xb, xt = train.iloc[i][sel].copy(), train.iloc[j][sel].copy(), test[sel].copy()
        elif fset == 'plain':
            sel = plain_features; xa, xb, xt = a[sel].copy(), b[sel].copy(), fold_test[sel].copy()
        else:
            sel = fe_features; xa, xb, xt = a[sel].copy(), b[sel].copy(), fold_test[sel].copy()
        for c in CAT_COLS:
            dtype = pd.CategoricalDtype(categories=np.sort(train[c].unique()))
            for fr in [xa, xb, xt]:
                fr[c] = fr[c].astype(dtype)
        params = dict(objective='binary:logistic', eval_metric='auc', tree_method='hist',
                      learning_rate=0.03, max_depth=depth, min_child_weight=20, subsample=0.8,
                      colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, seed=seed, device='cuda')
        da = xgb.DMatrix(xa, y[i], enable_categorical=True); db = xgb.DMatrix(xb, y[j], enable_categorical=True)
        dt = xgb.DMatrix(xt, enable_categorical=True)
        m = xgb.train(params, da, num_boost_round=6000, evals=[(db, 'va')], early_stopping_rounds=300, verbose_eval=False)
        best = m.best_iteration + 1
        oof[j] = m.predict(db, iteration_range=(0, best))
        pred += m.predict(dt, iteration_range=(0, best)) / 5
        del da, db, dt
    oof_all[name] = oof; pred_all[name] = pred
    results[name] = roc_auc_score(y, oof)
    print(f'{name}: OOF {results[name]:.6f}', flush=True)

# seed-averaged xgb_raw
seed_avg_oof = np.mean([oof_all[n] for n in ['xgb_raw_s42', 'xgb_raw_s2026', 'xgb_raw_s777']], axis=0)
seed_avg_pred = np.mean([pred_all[n] for n in ['xgb_raw_s42', 'xgb_raw_s2026', 'xgb_raw_s777']], axis=0)
print(f'xgb_raw_seedavg(3): OOF {roc_auc_score(y, seed_avg_oof):.6f}', flush=True)

# load old models OOF/test preds from previous experiment
def load_prev(variant):
    oof = np.zeros(len(train)); pred = np.zeros(len(test))
    for fold in range(5):
        z = np.load(PREV_RUNS / f'{variant}_fold{fold}.npz')
        oof[z['index']] = z['val']
        pred += z['pred'] / 5
    return oof, pred

old = {v: load_prev(v) for v in ['lgb_old', 'xgb_old', 'cat_old']}
for v in old:
    print(f'{v} (prev) OOF {roc_auc_score(y, old[v][0]):.6f}', flush=True)

# blends
def blend_auc(names_preds, y):
    o = np.zeros(len(y)); p = np.zeros(len(test))
    for name, w, (oo, pp) in names_preds:
        o += w * oo; p += w * pp
    return roc_auc_score(y, o), p

np.savez(OUT / 'experiment2_oof.npz', y=y, fold=fold_id, **{f'{k}_oof': v for k, v in oof_all.items()},
         seed_avg_oof=seed_avg_oof, **{f'{k}_pred': v for k, v in pred_all.items()}, seed_avg_pred=seed_avg_pred)

# candidate blends (old3 + new)
cands = {}
cands['old3+0.5_xgb_raw_seedavg'] = [('lgb', 0.125, old['lgb_old']), ('xgb', 0.175, old['xgb_old']),
                                      ('cat', 0.20, old['cat_old']), ('xgb_raw_sa', 0.50, (seed_avg_oof, seed_avg_pred))]
for name in ['xgb_plain_native', 'xgb_fe_native', 'xgb_raw_d3', 'xgb_raw_d5']:
    cands[f'old3+0.5_{name}'] = [('lgb', 0.125, old['lgb_old']), ('xgb', 0.175, old['xgb_old']),
                                 ('cat', 0.20, old['cat_old']), (name, 0.50, (oof_all[name], pred_all[name]))]

print('\nblend candidates:', flush=True)
for cn, spec in cands.items():
    auc, _ = blend_auc(spec, y)
    print(f'  {cn}: {auc:.6f}', flush=True)

print(f'DONE {time.time()-t0:.0f}s', flush=True)
