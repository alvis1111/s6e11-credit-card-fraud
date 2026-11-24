"""Final: depth 1 probe + d2 multi-seed average, blend."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent.parent
DATA = ROOT / 'data'
PREV_RUNS = ROOT / 'experiments' / '2026-11-01_lb_0.94762' / 'runs'
E3 = ROOT / 'experiments' / '2026-11-01_continue' / 'runs' / 'experiment3.npz'
CAT_COLS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']

raw = pd.read_csv(DATA / 'train.csv'); test_raw = pd.read_csv(DATA / 'test.csv')
y = raw.is_fraud.to_numpy()
train = raw.drop(columns=['id', 'is_fraud']).copy(); test = test_raw.drop(columns=['id']).copy()
for c in CAT_COLS:
    codes, _ = pd.factorize(pd.concat([train[c], test[c]]))
    train[c] = codes[:len(train)]; test[c] = codes[len(train):]
raw_features = [c for c in raw if c not in ('id', 'is_fraud')]
splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(train, y))

def run_xgb(depth, seed, mcw=20):
    oof = np.zeros(len(train)); pred = np.zeros(len(test))
    for fold, (i, j) in enumerate(splits):
        xa, xb, xt = train.iloc[i][raw_features].copy(), train.iloc[j][raw_features].copy(), test[raw_features].copy()
        for c in CAT_COLS:
            dt = pd.CategoricalDtype(categories=np.sort(train[c].unique()))
            for fr in [xa, xb, xt]:
                fr[c] = fr[c].astype(dt)
        params = dict(objective='binary:logistic', eval_metric='auc', tree_method='hist',
                      learning_rate=0.03, max_depth=depth, min_child_weight=mcw, subsample=0.8,
                      colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, seed=seed, device='cuda')
        da = xgb.DMatrix(xa, y[i], enable_categorical=True); db = xgb.DMatrix(xb, y[j], enable_categorical=True)
        dt = xgb.DMatrix(xt, enable_categorical=True)
        m = xgb.train(params, da, num_boost_round=6000, evals=[(db, 'va')], early_stopping_rounds=300, verbose_eval=False)
        best = m.best_iteration + 1
        oof[j] = m.predict(db, iteration_range=(0, best)); pred += m.predict(dt, iteration_range=(0, best)) / 5
        del da, db, dt
    return oof, pred

t0 = time.time()
e3 = np.load(E3)
d2_s42_oof = e3['d2_s42_oof']; d2_s42_pred = e3['d2_s42_pred']
d1_s42_oof, d1_s42_pred = run_xgb(1, 42)
d2_s2026_oof, d2_s2026_pred = run_xgb(2, 2026)
d2_s777_oof, d2_s777_pred = run_xgb(2, 777)
print(f'd1_s42: {roc_auc_score(y, d1_s42_oof):.6f}', flush=True)
print(f'd2_s2026: {roc_auc_score(y, d2_s2026_oof):.6f}', flush=True)
print(f'd2_s777: {roc_auc_score(y, d2_s777_oof):.6f}', flush=True)

d2_avg_oof = np.mean([d2_s42_oof, d2_s2026_oof, d2_s777_oof], axis=0)
d2_avg_pred = np.mean([d2_s42_pred, d2_s2026_pred, d2_s777_pred], axis=0)
print(f'd2_seedavg(3): {roc_auc_score(y, d2_avg_oof):.6f}', flush=True)

def load_prev(v):
    oof = np.zeros(len(train)); pred = np.zeros(len(test))
    for fold in range(5):
        z = np.load(PREV_RUNS / f'{v}_fold{fold}.npz')
        oof[z['index']] = z['val']; pred += z['pred'] / 5
    return oof, pred
old = {v: load_prev(v) for v in ['lgb_old', 'xgb_old', 'cat_old']}

cands = {
    'old3+0.5_d1_s42': (d1_s42_oof, d1_s42_pred),
    'old3+0.5_d2_seedavg': (d2_avg_oof, d2_avg_pred),
    'old3+0.5_d2_s42': (d2_s42_oof, d2_s42_pred),
}
best_name, best_auc, best_pred = None, 0, None
for name, (oo, pp) in cands.items():
    o = 0.125*old['lgb_old'][0] + 0.175*old['xgb_old'][0] + 0.20*old['cat_old'][0] + 0.5*oo
    p = 0.125*old['lgb_old'][1] + 0.175*old['xgb_old'][1] + 0.20*old['cat_old'][1] + 0.5*pp
    a = roc_auc_score(y, o)
    print(f'{name}: {a:.6f}', flush=True)
    if a > best_auc:
        best_auc, best_name, best_pred = a, name, p
print(f'\nBEST {best_name} OOF {best_auc:.6f}', flush=True)
pd.DataFrame({'id': test_raw['id'], 'is_fraud': best_pred}).to_csv(ROOT / 'submission.csv', index=False)
print(f'saved (elapsed {time.time()-t0:.0f}s)', flush=True)
