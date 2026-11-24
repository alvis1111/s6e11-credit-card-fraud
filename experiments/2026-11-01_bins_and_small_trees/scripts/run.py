"""Round 3: compare new hypotheses with the archived 0.94793 model."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import SplineTransformer, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

CAT = ['merchant_category','card_type','auth_method','channel','device_type']
VARIANTS = ['xgb_bin1024','xgb_full','xgb_onehot','xgb_slow','lgb4','lgb7','cat4','gam','gam_pair']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--variants',nargs='+',default=VARIANTS,choices=VARIANTS)
    parser.add_argument('--folds',type=int,nargs='+',default=[0])
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(args.project/'data/train.csv')
    test=pd.read_csv(args.project/'data/test.csv')
    y=raw.is_fraud.to_numpy(dtype=np.int8)
    x=raw.drop(columns=['id','is_fraud'])
    xt=test.drop(columns='id')
    maps={}
    for c in CAT:
        codes,levels=pd.factorize(pd.concat([x[c],xt[c]]))
        maps[c]=levels.tolist()
        x[c]=codes[:len(x)]; xt[c]=codes[len(x):]
    splits=list(StratifiedKFold(5,shuffle=True,random_state=42).split(x,y))
    fold_ids=np.empty(len(y),dtype=np.int8)
    for f,(_,j) in enumerate(splits): fold_ids[j]=f
    np.savez(args.output/'labels.npz',y=y,fold=fold_ids,test_id=test.id.to_numpy(),train_id=raw.id.to_numpy())
    source=args.project/'experiments/2026-11-01_d2_seed_ensemble/results/seed_ensemble_predictions.npz'
    baseline=np.load(source)
    cv=baseline['candidate_oof']; cp=baseline['candidate_test']
    old_submission=pd.read_csv(args.project/'submission.csv')
    assert old_submission.id.equals(test.id)
    assert np.allclose(old_submission.is_fraud,cp,rtol=0,atol=1e-15),'Project current best changed; inspect before training.'
    np.savez_compressed(args.output/'baseline.npz',oof=cv,pred=cp)
    manifest=dict(baseline_public_score_recorded=0.94793,baseline_oof=roc_auc_score(y,cv),source_baseline=str(source),source_submission_sha256=sha(args.project/'submission.csv'),train_sha256=sha(args.project/'data/train.csv'),test_sha256=sha(args.project/'data/test.csv'),xgboost=xgb.__version__,lightgbm=lgb.__version__,fold_seed=42,category_maps=maps)
    manifest_path=args.output/'manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text())==manifest,'Data or environment changed; use fresh output directory.'
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    for fold in args.folds:
        i,j=splits[fold]
        for variant in args.variants:
            dest=args.output/f'{variant}_fold{fold}.npz'
            meta=dest.with_suffix('.json')
            if dest.exists() and meta.exists():
                print('CACHED',variant,fold,flush=True); continue
            t=time.time()
            print('START',variant,fold,flush=True)
            a,b,c=x.iloc[i].copy(),x.iloc[j].copy(),xt.copy()
            params={}
            if variant.startswith('xgb'):
                for col in CAT:
                    dtype=pd.CategoricalDtype(categories=np.arange(len(maps[col])))
                    for frame in (a,b,c): frame[col]=frame[col].astype(dtype)
                params=dict(objective='binary:logistic',eval_metric='auc',tree_method='hist',device='cuda',max_depth=2,min_child_weight=20,learning_rate=.03,subsample=.8,colsample_bytree=.8,reg_alpha=.1,reg_lambda=1,seed=42,nthread=8)
                rounds,stop=8000,400
                if variant=='xgb_bin1024': params.update(max_bin=1024)
                if variant=='xgb_full': params.update(max_bin=1024,subsample=1.,colsample_bytree=1.)
                if variant=='xgb_onehot': params.update(max_cat_to_onehot=32,max_bin=512)
                if variant=='xgb_slow':
                    params.update(learning_rate=.01,max_bin=512)
                    rounds,stop=18000,900
                da=xgb.DMatrix(a,y[i],enable_categorical=True,nthread=8)
                db=xgb.DMatrix(b,y[j],enable_categorical=True,nthread=8)
                dc=xgb.DMatrix(c,enable_categorical=True,nthread=8)
                model=xgb.train(params,da,num_boost_round=rounds,evals=[(db,'valid')],early_stopping_rounds=stop,verbose_eval=False)
                best=model.best_iteration+1
                vp=model.predict(db,iteration_range=(0,best)); tp=model.predict(dc,iteration_range=(0,best))
                model.save_model(dest.with_suffix('.ubj'))
                del da,db,dc
            elif variant.startswith('lgb'):
                params=dict(objective='binary',metric='auc',num_leaves=4 if variant=='lgb4' else 7,max_depth=-1,learning_rate=.025,min_child_samples=100,bagging_fraction=.9,bagging_freq=1,feature_fraction=.9,lambda_l1=.1,lambda_l2=1,max_bin=511,verbosity=-1,num_threads=8,seed=42)
                model=lgb.train(params,lgb.Dataset(a,y[i],categorical_feature=CAT),num_boost_round=10000,valid_sets=[lgb.Dataset(b,y[j],categorical_feature=CAT)],callbacks=[lgb.early_stopping(500,verbose=False)])
                best=model.best_iteration
                vp=model.predict(b); tp=model.predict(c)
                model.save_model(str(dest.with_suffix('.model.txt')))
            elif variant=='cat4':
                params=dict(iterations=8000,depth=4,learning_rate=.03,l2_leaf_reg=3,loss_function='Logloss',eval_metric='AUC',task_type='GPU',devices='0',gpu_ram_part=.5,thread_count=8,cat_features=CAT,one_hot_max_size=20,random_seed=42,early_stopping_rounds=500,allow_writing_files=False,verbose=False)
                model=CatBoostClassifier(**params)
                model.fit(a,y[i],eval_set=(b,y[j]),use_best_model=True)
                best=model.tree_count_; vp=model.predict_proba(b)[:,1];tp=model.predict_proba(c)[:,1]
                model.save_model(str(dest.with_suffix('.cbm')))
            else:
                numeric=['amount_usd','hours_since_last_txn','distance_from_home_km','account_balance_usd','velocity_score','merchant_risk_score']
                if variant=='gam_pair':
                    pairs=[('merchant_risk_score','velocity_score'),('cvv_retry_count','velocity_score'),('amount_usd','velocity_score'),('customer_age','merchant_risk_score'),('cvv_retry_count','merchant_risk_score')]
                    for first,second in pairs:
                        col=first+'__'+second
                        for frame in (a,b,c): frame[col]=frame[first]*frame[second]
                        numeric.append(col)
                transformers=[]
                for col in numeric:
                    knots=np.unique(np.quantile(a[col],np.linspace(0,1,12))).reshape(-1,1)
                    transformers.append(('spline_'+str(len(transformers)),SplineTransformer(knots=knots,degree=3,include_bias=False,sparse_output=True,extrapolation='constant'),[col]))
                other=[col for col in a if col not in numeric]
                transformers.append(('discrete',OneHotEncoder(handle_unknown='ignore',sparse_output=True),other))
                params=dict(C=1.,solver='lbfgs',max_iter=600,tol=1e-7)
                prep=ColumnTransformer(transformers,sparse_threshold=1.)
                model=make_pipeline(prep,LogisticRegression(**params))
                with threadpool_limits(limits=8):
                    model.fit(a,y[i]);vp=model.predict_proba(b)[:,1];tp=model.predict_proba(c)[:,1]
                best=int(model[-1].n_iter_[0])
                joblib.dump(model,dest.with_suffix('.joblib'),compress=3)
            assert np.isfinite(vp).all() and np.isfinite(tp).all()
            auc=float(roc_auc_score(y[j],vp))
            blend_auc={str(w):float(roc_auc_score(y[j],(1-w)*cv[j]+w*vp)) for w in [.15,.3,.5]}
            result=dict(variant=variant,fold=fold,auc=auc,baseline_auc=float(roc_auc_score(y[j],cv[j])),blend_auc=blend_auc,best_iteration=int(best),seconds=time.time()-t,params=params)
            np.savez_compressed(dest,index=j,val=vp,pred=tp)
            meta.write_text(json.dumps(result,indent=2),encoding='utf-8')
            print('RESULT',json.dumps({k:v for k,v in result.items() if k!='params'}),flush=True)
            del a,b,c,model


if __name__=='__main__': main()
