"""Reproducible S6E11 experiments; all artifacts confined to --out-dir."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from features import base_fe, add_encodings

CAT_COLS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
SMOOTH = 20
ENC_COLS = [f'{c}_{suffix}' for c in CAT_COLS for suffix in ['te', 'freq', 'amtmed', 'amt_dev']]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--variants', nargs='+', default=['lgb_old', 'xgb_old', 'cat_old', 'cat_native', 'xgb_raw', 'lgb_small'])
    p.add_argument('--folds', nargs='+', type=int, default=[0])
    p.add_argument('--threads', type=int, default=8)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    raw = pd.read_csv(args.source_dir / 'data/train.csv')
    test_raw = pd.read_csv(args.source_dir / 'data/test.csv')
    y = raw.is_fraud.to_numpy()
    train = base_fe(raw)
    test = base_fe(test_raw)
    category_maps = {}
    for c in CAT_COLS:
        codes, levels = pd.factorize(pd.concat([train[c], test[c]]))
        category_maps[c] = levels.tolist()
        train[c] = codes[:len(train)]
        test[c] = codes[len(train):]
    train['_y'] = y
    (args.out_dir / 'category_maps.json').write_text(json.dumps(category_maps, indent=2), encoding='utf-8')
    features = [c for c in train if c not in ['id', 'is_fraud', '_y']] + ENC_COLS
    plain_features = [c for c in train if c not in ['id', 'is_fraud', '_y']]
    raw_features = [c for c in raw if c not in ['id', 'is_fraud']]
    _, legacy_test = add_encodings(train, test, y.mean())
    # Inputs and environment are recorded so checkpoint reuse can be audited.
    manifest = dict(source=str(args.source_dir), versions=dict(pandas=pd.__version__, numpy=np.__version__, lightgbm=lgb.__version__, xgboost=xgb.__version__), train_shape=list(raw.shape), test_shape=list(test_raw.shape), seed=42, n_splits=5, threads=args.threads)
    (args.out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(train, y))
    fold_id = np.empty(len(train), dtype=np.int8)
    for f, (_, j) in enumerate(splits):
        fold_id[j] = f
    np.savez(args.out_dir / 'labels.npz', y=y, fold=fold_id, train_id=raw.id.to_numpy(), test_id=test.id.to_numpy())
    for fold in args.folds:
        i, j = splits[fold]
        a = train.iloc[i].copy()
        b = train.iloc[j].copy()
        a, b = add_encodings(a, b, y.mean())
        # Important correction: use each model's training fold to encode its test rows.
        _, fold_test = add_encodings(train.iloc[i], test, y.mean())
        for variant in args.variants:
            dest = args.out_dir / f'{variant}_fold{fold}.npz'
            meta_path = dest.with_suffix('.json')
            if dest.exists() and meta_path.exists():
                print('cached', meta_path.read_text(encoding='utf-8'), flush=True)
                continue
            t0 = time.time()
            print(f'START {variant} fold {fold}', flush=True)
            selected = features if variant.endswith('_old') else plain_features
            if variant == 'xgb_raw':
                selected = raw_features
            xa, xb, xt = a[selected].copy(), b[selected].copy(), fold_test[selected].copy()
            legacy_pred = None
            if variant.startswith('lgb'):
                params = dict(objective='binary', metric='auc', learning_rate=0.03, num_leaves=63, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, n_jobs=args.threads, seed=42, verbosity=-1)
                if variant == 'lgb_small':
                    params.update(num_leaves=15, min_child_samples=100, max_bin=255)
                model = lgb.train(params, lgb.Dataset(xa, y[i], categorical_feature=CAT_COLS), num_boost_round=6000, valid_sets=[lgb.Dataset(xb, y[j], categorical_feature=CAT_COLS)], callbacks=[lgb.early_stopping(300, verbose=False)])
                val = model.predict(xb)
                pred = model.predict(xt)
                best = model.best_iteration
                importance = dict(zip(selected, model.feature_importance(importance_type='gain').tolist()))
                model.save_model(str(dest.with_suffix('.model.txt')))
                if variant.endswith('_old'):
                    legacy_pred = model.predict(legacy_test[selected])
            elif variant.startswith('xgb'):
                params = dict(objective='binary:logistic', eval_metric='auc', tree_method='hist', learning_rate=0.03, max_depth=7, min_child_weight=30, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, n_jobs=args.threads, seed=42)
                native = variant == 'xgb_raw'
                if native:
                    params.update(max_depth=4, min_child_weight=20, device='cuda')
                    for c in CAT_COLS:
                        dtype = pd.CategoricalDtype(categories=np.sort(train[c].unique()))
                        for frame in [xa, xb, xt]:
                            frame[c] = frame[c].astype(dtype)
                da = xgb.DMatrix(xa, y[i], enable_categorical=native, nthread=args.threads)
                db = xgb.DMatrix(xb, y[j], enable_categorical=native, nthread=args.threads)
                dt = xgb.DMatrix(xt, enable_categorical=native, nthread=args.threads)
                model = xgb.train(params, da, num_boost_round=6000, evals=[(db, 'va')], early_stopping_rounds=300, verbose_eval=False)
                best = model.best_iteration + 1
                val = model.predict(db, iteration_range=(0, best))
                pred = model.predict(dt, iteration_range=(0, best))
                importance = model.get_score(importance_type='gain')
                model.save_model(dest.with_suffix('.ubj'))
                if variant.endswith('_old'):
                    legacy_pred = model.predict(xgb.DMatrix(legacy_test[selected], nthread=args.threads), iteration_range=(0, best))
                del da, db, dt
            elif variant.startswith('cat'):
                params = dict(loss_function='Logloss', eval_metric='AUC', learning_rate=0.03, depth=6, l2_leaf_reg=3.0, random_seed=42, verbose=False, thread_count=args.threads, iterations=6000, early_stopping_rounds=300, allow_writing_files=False)
                if variant == 'cat_native':
                    params.update(cat_features=CAT_COLS, one_hot_max_size=20)
                model = CatBoostClassifier(**params)
                model.fit(xa, y[i], eval_set=(xb, y[j]), use_best_model=True)
                best = model.tree_count_
                val = model.predict_proba(xb)[:, 1]
                pred = model.predict_proba(xt)[:, 1]
                importance = dict(zip(selected, model.feature_importances_.tolist()))
                model.save_model(str(dest.with_suffix('.cbm')))
                if variant.endswith('_old'):
                    legacy_pred = model.predict_proba(legacy_test[selected])[:, 1]
            else:
                raise ValueError(variant)
            auc = roc_auc_score(y[j], val)
            result = dict(variant=variant, fold=fold, auc=auc, best_iteration=int(best), seconds=time.time()-t0, features=len(selected), top_features=sorted(importance.items(), key=lambda kv: kv[1], reverse=True)[:15], params=params)
            np.savez_compressed(dest, index=j, val=val, pred=pred, legacy_pred=pred if legacy_pred is None else legacy_pred)
            meta_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
            print('RESULT', json.dumps(result), flush=True)
            del model, xa, xb, xt
    print(f'DONE elapsed {time.time()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
