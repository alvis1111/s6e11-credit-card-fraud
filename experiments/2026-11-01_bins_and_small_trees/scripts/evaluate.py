import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--folds',type=int,nargs='+',default=[0])
    p.add_argument('--candidate',default=None)
    p.add_argument('--weight',type=float,default=.5)
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    labels=np.load(args.runs/'labels.npz'); baseline=np.load(args.runs/'baseline.npz')
    mask=np.isin(labels['fold'],args.folds); y=labels['y'][mask]; fold=labels['fold'][mask]
    base=baseline['oof'][mask]
    rows=[]; arrays={}; test_arrays={}
    def score(name,values):
        row=dict(name=name,auc=float(roc_auc_score(y,values)),delta=float(roc_auc_score(y,values)-roc_auc_score(y,base)))
        for f in args.folds:
            m=fold==f
            row[f'fold{f}']=float(roc_auc_score(y[m],values[m]))
            row[f'delta{f}']=float(roc_auc_score(y[m],values[m])-roc_auc_score(y[m],base[m]))
        if len(args.folds)>1 and 0 in args.folds:
            m=fold!=0
            row['excluding_fold0_auc']=float(roc_auc_score(y[m],values[m]))
            row['excluding_fold0_delta']=float(roc_auc_score(y[m],values[m])-roc_auc_score(y[m],base[m]))
        rows.append(row)
    score('baseline_0.94793',base)
    names=sorted({f.stem.rsplit('_fold',1)[0] for f in args.runs.glob('*_fold*.npz')})
    for name in names:
        files=[args.runs/f'{name}_fold{f}.npz' for f in args.folds]
        if not all(f.exists() for f in files): continue
        oof=np.full(len(labels['y']),np.nan); preds=[]
        for f,file in zip(args.folds,files):
            z=np.load(file)
            assert np.array_equal(np.sort(z['index']),np.flatnonzero(labels['fold']==f))
            assert np.isfinite(z['val']).all() and np.isfinite(z['pred']).all()
            oof[z['index']]=z['val']; preds.append(z['pred'])
        arrays[name]=oof[mask]; test_arrays[name]=np.mean(preds,axis=0)
        score(name,arrays[name])
        for w in [.15,.3,.5,.75]: score(f'{name}_weight{w}',(1-w)*base+w*arrays[name])
    if 'xgb_full' in arrays and 'lgb4' in arrays:
        name='xgb_full_lgb4_average'
        arrays[name]=.5*arrays['xgb_full']+.5*arrays['lgb4']
        test_arrays[name]=.5*test_arrays['xgb_full']+.5*test_arrays['lgb4']
        score(name,arrays[name])
        for w in [.15,.3,.5,.75]: score(f'{name}_weight{w}',(1-w)*base+w*arrays[name])
    rows.sort(key=lambda r:r['auc'],reverse=True)
    (args.output/'metrics.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    pd.DataFrame(rows).to_csv(args.output/'metrics.csv',index=False)
    print(pd.DataFrame(rows).head(12).to_string(index=False),flush=True)
    if len(args.folds)==5:
        np.savez_compressed(args.output/'predictions.npz',y=y,fold=fold,baseline_oof=base,baseline_test=baseline['pred'],**{k+'_oof':v for k,v in arrays.items()},**{k+'_test':v for k,v in test_arrays.items()})
        if args.candidate:
            assert args.candidate in arrays
            w=args.weight
            oof=(1-w)*base+w*arrays[args.candidate]
            pred=(1-w)*baseline['pred']+w*test_arrays[args.candidate]
            delta=roc_auc_score(y,oof)-roc_auc_score(y,base)
            improved=sum(roc_auc_score(y[fold==f],oof[fold==f])>roc_auc_score(y[fold==f],base[fold==f]) for f in range(5))
            validation=dict(candidate=args.candidate,weight=w,baseline_auc=float(roc_auc_score(y,base)),candidate_auc=float(roc_auc_score(y,oof)),delta_auc=float(delta),improved_folds=improved,selection_rule='Overall AUC improves, positive delta excluding screening fold 0, and at least 4/5 folds improve.')
            remaining=fold!=0
            validation['confirmation_delta']=float(roc_auc_score(y[remaining],oof[remaining])-roc_auc_score(y[remaining],base[remaining]))
            validation['selected']=bool(delta>0 and improved>=4 and validation['confirmation_delta']>0)
            if validation['selected']:
                assert len(pred)==len(labels['test_id'])==299984 and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
                sub=pd.DataFrame({'id':labels['test_id'],'is_fraud':pred})
                assert sub.id.is_unique
                path=args.output/'submission_candidate.csv'; sub.to_csv(path,index=False)
                check=pd.read_csv(path)
                assert check.id.equals(sub.id) and check.columns.tolist()==['id','is_fraud']
                validation.update(rows=len(check),minimum=float(check.is_fraud.min()),maximum=float(check.is_fraud.max()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),public_score=None)
                np.savez_compressed(args.output/'candidate_predictions.npz',oof=oof,pred=pred)
            (args.output/'validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
            print('VALIDATION',json.dumps(validation),flush=True)


if __name__=='__main__':main()
