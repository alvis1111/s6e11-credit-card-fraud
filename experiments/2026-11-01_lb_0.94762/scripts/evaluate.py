"""Evaluate complete folds, compare fixed blends, and export only complete predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


def load(run, name, folds, labels):
    oof = np.full(len(labels['y']), np.nan)
    predictions = []
    legacy = []
    for f in folds:
        path = run / f'{name}_fold{f}.npz'
        if not path.exists():
            return None
        z = np.load(path)
        expected = np.flatnonzero(labels['fold'] == f)
        assert np.array_equal(np.sort(z['index']), expected), f'Fold index mismatch: {path}'
        assert len(z['pred']) == len(labels['test_id']), f'Test length mismatch: {path}'
        assert np.isfinite(z['val']).all() and np.isfinite(z['pred']).all()
        oof[z['index']] = z['val']
        predictions.append(z['pred'])
        legacy.append(z['legacy_pred'])
    return oof, np.mean(predictions, axis=0), np.mean(legacy, axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--folds', type=int, nargs='+', default=list(range(5)))
    p.add_argument('--variants', nargs='+', default=['lgb_old','xgb_old','cat_old','cat_native','xgb_raw','lgb_small'])
    p.add_argument('--candidate', default='baseline_prob+0.50_xgb_raw', help='Preselected after fold 0, before confirmation folds.')
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    labels = dict(np.load(args.run_dir / 'labels.npz'))
    mask = np.isin(labels['fold'], args.folds)
    y = labels['y'][mask]
    fold = labels['fold'][mask]
    data = {name: load(args.run_dir, name, args.folds, labels) for name in args.variants}
    data = {k:v for k,v in data.items() if v is not None}
    results = []
    candidates = {}
    preds = {}
    for name, (v, t, _) in data.items():
        candidates[name] = v[mask]
        preds[name] = t
    if 'xgb_raw' in data and 'lgb_small' in data:
        candidates['simple_pair_prob'] = .5*data['xgb_raw'][0][mask] + .5*data['lgb_small'][0][mask]
        preds['simple_pair_prob'] = .5*data['xgb_raw'][1] + .5*data['lgb_small'][1]
    old = ['lgb_old', 'xgb_old', 'cat_old']
    if all(k in data for k in old):
        weights = np.array([.25,.35,.4])
        vr = np.array([rankdata(data[k][0][mask])/len(y) for k in old])
        tr = np.array([rankdata(data[k][1])/len(data[k][1]) for k in old])
        candidates['baseline_rank'] = weights @ vr
        preds['baseline_rank'] = weights @ tr
        for transform in ['prob','logit','sqrt']:
            def convert(v):
                if transform == 'logit':
                    return logit(np.clip(v, 1e-7, 1-1e-7))
                return np.sqrt(v) if transform == 'sqrt' else v
            v = weights @ np.array([convert(data[k][0][mask]) for k in old])
            t = weights @ np.array([convert(data[k][1]) for k in old])
            candidates[f'baseline_{transform}'] = v
            preds[f'baseline_{transform}'] = expit(t) if transform == 'logit' else t
        extras = [k for k in data if k not in old]
        for name in extras:
            rv = rankdata(data[name][0][mask])/len(y)
            rt = rankdata(data[name][1])/len(data[name][1])
            for weight in [.15,.30,.50]:
                key = f'baseline_rank+{weight:.2f}_{name}'
                candidates[key] = (1-weight)*candidates['baseline_rank'] + weight*rv
                preds[key] = (1-weight)*preds['baseline_rank'] + weight*rt
                key = f'baseline_prob+{weight:.2f}_{name}'
                candidates[key] = (1-weight)*candidates['baseline_prob'] + weight*data[name][0][mask]
                preds[key] = (1-weight)*preds['baseline_prob'] + weight*data[name][1]
    for name, v in candidates.items():
        row = dict(name=name, auc=float(roc_auc_score(y,v)))
        for f in args.folds:
            m = fold == f
            row[f'fold_{f}'] = float(roc_auc_score(y[m],v[m]))
        if 0 in args.folds and len(args.folds)>1:
            m = fold != 0
            row['confirmation_auc_excluding_fold0'] = float(roc_auc_score(y[m],v[m]))
        results.append(row)
    results.sort(key=lambda row:row['auc'], reverse=True)
    print(json.dumps(results, indent=2), flush=True)
    (args.out_dir/'metrics.json').write_text(json.dumps(results, indent=2),encoding='utf-8')
    pd.DataFrame(results).to_csv(args.out_dir/'metrics.csv', index=False)
    if len(args.folds)==5:
        # Keep all OOF predictions for later, reproducible blend comparisons.
        keep = set(data) | {'baseline_rank',args.candidate}
        np.savez_compressed(args.out_dir/'oof_predictions.npz',y=y, fold=fold, **{k:v for k,v in candidates.items() if k in keep})
        np.savez_compressed(args.out_dir/'test_predictions.npz',id=labels['test_id'], **{k:v for k,v in preds.items() if k in keep})
        for name in ['baseline_rank', args.candidate]:
            if name not in preds:
                continue
            v = preds[name]
            assert len(v)==len(labels['test_id']) and np.isfinite(v).all()
            assert ((v>=0)&(v<=1)).all()
            file = 'submission_corrected_baseline.csv' if name=='baseline_rank' else 'submission_candidate.csv'
            pd.DataFrame(dict(id=labels['test_id'],is_fraud=v)).to_csv(args.out_dir/file,index=False)


if __name__=='__main__':
    main()
