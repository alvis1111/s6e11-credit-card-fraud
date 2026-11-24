"""Bounded EBM refinement with fixed outer folds and untouched validation labels."""
import argparse
import hashlib
import json
import os
import platform
import sys
import sysconfig
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
(HERE/'tmp/joblib').mkdir(parents=True,exist_ok=True)
os.environ['JOBLIB_TEMP_FOLDER']=str(HERE/'tmp/joblib')
# The sandbox omits this Windows architecture variable; the official library
# uses platform.machine() to locate the bundled native DLL.
if os.name == 'nt' and not os.environ.get('PROCESSOR_ARCHITECTURE') and sysconfig.get_platform() == 'win-amd64':
    os.environ['PROCESSOR_ARCHITECTURE'] = 'AMD64'
sys.path.insert(0, str(HERE / 'vendor'))
import joblib
import numpy as np
import pandas as pd
import interpret
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

PROJECT = Path('C:/Users/GEM07/OneDrive/Desktop/s6e11-credit-card-fraud')
PRIOR = PROJECT / 'experiments/2026-11-02_high_bin_ebm'
CONFIGS = {
    'long4': dict(max_bins=1024, outer_bags=4, max_rounds=8000),
    'bins4096': dict(max_bins=4096, outer_bags=4, max_rounds=8000),
}

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024*1024), b''):
            h.update(part)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=CONFIGS, required=True)
    parser.add_argument('--folds', nargs='+', type=int, default=[0])
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--output', type=Path, default=HERE/'runs')
    args = parser.parse_args()
    prior = args.project / 'experiments/2026-11-02_high_bin_ebm'
    args.output.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.project/'data/train.csv')
    test = pd.read_csv(args.project/'data/test.csv')
    x = raw.drop(columns=['id','is_fraud'])
    xt = test.drop(columns='id')
    y = raw.is_fraud.to_numpy(dtype=np.int8)
    high = np.load(prior/'results/high_bin_predictions.npz')
    base = np.load(prior/'results/ebm_blend_predictions.npz')
    assert np.array_equal(high['y'], y)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y))
    for fold, (_, j) in enumerate(splits):
        assert (high['fold'][j] == fold).all()
    manifest = dict(train_sha256=sha(args.project/'data/train.csv'),
                    test_sha256=sha(args.project/'data/test.csv'),
                    baseline_sha256=sha(prior/'results/ebm_blend_predictions.npz'),
                    high_bin_sha256=sha(prior/'results/high_bin_predictions.npz'),
                    baseline_auc=float(roc_auc_score(y, base['oof'])),
                    feature_names=list(x), interpret=interpret.__version__,
                    fold_seed=42, public_best=0.94793)
    mp = args.output/'manifest.json'
    if mp.exists():
        assert json.loads(mp.read_text()) == manifest, 'Use a fresh directory for changed inputs.'
    if not mp.exists():
        mp.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if not (args.output/'reference.npz').exists():
        np.savez_compressed(args.output/'reference.npz', y=y, fold=high['fold'],
                            train_id=raw.id.to_numpy(), test_id=test.id.to_numpy(),
                            baseline_oof=base['oof'], baseline_test=base['pred'],
                            high_oof=high['high_bin_both_oof'], high_test=high['high_bin_both_test'],
                            prior_ebm_oof=base['ebm_oof'], prior_ebm_test=base['ebm_test'])
    params = dict(interactions=10, max_interaction_bins=64, learning_rate=.02,
                  early_stopping_rounds=100, min_samples_leaf=20, reg_lambda=1.,
                  n_jobs=4, random_state=42, **CONFIGS[args.variant])
    for fold in args.folds:
        i,j = splits[fold]
        dest = args.output/f'{args.variant}_fold{fold}.npz'
        if dest.exists() and dest.with_suffix('.json').exists():
            assert json.loads(dest.with_suffix('.json').read_text())['params']==params
            print('CACHED',args.variant,fold,flush=True)
            continue
        start = time.time()
        print('START',args.variant,fold,json.dumps(params),flush=True)
        model = ExplainableBoostingClassifier(**params)
        # All internal bagging/validation/interaction selection uses only outer training rows.
        model.fit(x.iloc[i],y[i])
        val = model.predict_proba(x.iloc[j])[:,1]
        pred = model.predict_proba(xt)[:,1]
        assert np.isfinite(val).all() and np.isfinite(pred).all()
        fixed = .7*high['high_bin_both_oof'][j]+.3*val
        half = .5*base['oof'][j]+.5*fixed
        auc = lambda p: float(roc_auc_score(y[j],p))
        result = dict(variant=args.variant,fold=fold,params=params,seconds=time.time()-start,
                      auc=auc(val),baseline_auc=auc(base['oof'][j]),
                      replacement_auc=auc(fixed),half_replacement_auc=auc(half),
                      best_iteration=np.asarray(model.best_iteration_).tolist(),
                      term_names=list(model.term_names_))
        np.savez_compressed(dest,index=j,val=val,pred=pred)
        joblib.dump(model,dest.with_suffix('.joblib'),compress=3)
        result['model_sha256']=sha(dest.with_suffix('.joblib'))
        dest.with_suffix('.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print('RESULT',json.dumps({k:v for k,v in result.items() if k not in ['params','term_names']}),flush=True)

if __name__=='__main__':
    main()
