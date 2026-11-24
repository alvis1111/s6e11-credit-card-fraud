"""S6E11 credit-card-fraud LightGBM baseline: 5-fold OOF AUC + fold-averaged submission."""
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

def feature_engineer(tr, te):
    tr, te = tr.copy(), te.copy()
    for df in (tr, te):
        df['log_amount'] = np.log1p(df['amount_usd'])
        df['log_balance'] = np.log1p(df['account_balance_usd'])
        df['amount_balance_ratio'] = df['amount_usd'] / (df['account_balance_usd'] + 1.0)
        df['amount_x_velocity'] = df['amount_usd'] * df['velocity_score']
        df['amount_x_txn24h'] = df['amount_usd'] * df['txn_count_last_24h']
        df['risk_x_velocity'] = df['merchant_risk_score'] * df['velocity_score']
        df['risk_x_amount'] = df['merchant_risk_score'] * df['amount_usd']
        df['dist_x_velocity'] = df['distance_from_home_km'] * df['velocity_score']
    # consistent categorical encoding across train+test
    for c in CAT_COLS:
        codes, _ = pd.factorize(pd.concat([tr[c], te[c]], axis=0))
        tr[c] = codes[:len(tr)]
        te[c] = codes[len(tr):]
    return tr, te

train, test = feature_engineer(train, test)
FEATURES = [c for c in train.columns if c not in ('id', 'is_fraud')]
X, y = train[FEATURES], train['is_fraud']
X_test = test[FEATURES]
print(f'features: {len(FEATURES)}', flush=True)

params = dict(
    objective='binary', metric='auc', boosting='gbdt',
    learning_rate=0.06, num_leaves=127, min_child_samples=60,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=1.0, n_jobs=-1, seed=42, verbosity=-1,
)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(X))
pred = np.zeros(len(X_test))
for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
    dtrain = lgb.Dataset(X.iloc[tr_idx], y.iloc[tr_idx], categorical_feature=CAT_COLS)
    dvalid = lgb.Dataset(X.iloc[va_idx], y.iloc[va_idx], categorical_feature=CAT_COLS)
    model = lgb.train(params, dtrain, num_boost_round=3000, valid_sets=[dvalid],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
    oof[va_idx] = model.predict(X.iloc[va_idx], num_iteration=model.best_iteration)
    pred += model.predict(X_test, num_iteration=model.best_iteration) / skf.n_splits
    auc = roc_auc_score(y.iloc[va_idx], oof[va_idx])
    print(f'fold {fold}: AUC {auc:.6f}  best_iter {model.best_iteration}', flush=True)

print(f'\nOOF AUC: {roc_auc_score(y, oof):.6f}   (elapsed {time.time()-t0:.0f}s)', flush=True)

sub = pd.DataFrame({'id': test['id'], 'is_fraud': pred})
sub.to_csv('submission.csv', index=False)
print(f'saved submission.csv  rows={len(sub)}', flush=True)
