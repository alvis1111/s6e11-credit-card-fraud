"""Select on fold 0, then assess the frozen recipe on the remaining folds."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run import PROJECT, sha
from paired_auc import compare
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--select', action='store_true')
    parser.add_argument('--runs',type=Path,default=HERE/'runs')
    parser.add_argument('--output',type=Path,default=HERE.parents[1]/'outputs/ebm_refine')
    parser.add_argument('--project',type=Path,default=PROJECT)
    args=parser.parse_args()
    selection_path=HERE/'selection.json'
    if args.select:
        results=[]
        for variant in ['long4','bins4096']:
            path=args.runs/f'{variant}_fold0.json'
            if path.exists():
                r=json.loads(path.read_text())
                results.append(r)
                if r['replacement_auc']-r['baseline_auc']>=.00002:
                    selection=dict(variant=variant,recipe='replace',pilot_delta=r['replacement_auc']-r['baseline_auc'])
                    break
        else:
            if len(results)<2:
                print('NEXT: run bins4096 pilot',flush=True)
                return
            best=max(results,key=lambda r:r['half_replacement_auc']-r['baseline_auc'])
            if best['half_replacement_auc']-best['baseline_auc']<.00002:
                print('STOP: no sufficient pilot gain',flush=True)
                return
            selection=dict(variant=best['variant'],recipe='half_replace',pilot_delta=best['half_replacement_auc']-best['baseline_auc'])
        selection.update(protocol_sha256=sha(HERE/'protocol.json'),confirmation_folds=[1,2,3,4])
        if selection_path.exists():
            assert json.loads(selection_path.read_text())==selection,'Frozen selection changed.'
        selection_path.write_text(json.dumps(selection,indent=2),encoding='utf-8')
        print(json.dumps(selection,indent=2),flush=True)
        return
    selection=json.loads(selection_path.read_text())
    assert selection['protocol_sha256']==sha(HERE/'protocol.json')
    variant=selection['variant']
    r=np.load(args.runs/'reference.npz')
    y,fold=r['y'],r['fold']
    oof=np.full(len(y),np.nan)
    test=[]
    checks=[]
    sample_test=pd.read_csv(args.project/'data/test.csv',nrows=1000).drop(columns='id')
    seen=np.zeros(len(y),dtype=np.int8)
    for f in range(5):
        path=args.runs/f'{variant}_fold{f}.npz'
        z=np.load(path)
        j=z['index']
        assert np.array_equal(j,np.flatnonzero(fold==f))
        assert np.isfinite(z['val']).all() and np.isfinite(z['pred']).all()
        assert len(z['pred'])==len(r['test_id'])
        oof[j]=z['val']; seen[j]+=1; test.append(z['pred'])
        model=joblib.load(path.with_suffix('.joblib'))
        recomputed=model.predict_proba(sample_test)[:,1]
        error=float(np.max(np.abs(recomputed-z['pred'][:1000])))
        assert error<1e-14
        checks.append(dict(fold=f,rows=1000,max_abs_error=error,model_sha256=sha(path.with_suffix('.joblib'))))
        del model
    assert (seen==1).all() and np.isfinite(oof).all()
    pred=np.mean(test,axis=0)
    candidate=.7*r['high_oof']+.3*oof
    candidate_test=.7*r['high_test']+.3*pred
    if selection['recipe']=='half_replace':
        candidate=.5*candidate+.5*r['baseline_oof']
        candidate_test=.5*candidate_test+.5*r['baseline_test']
    b=r['baseline_oof']
    rows=[]
    for name,p in [('baseline',b),('refined_ebm',oof),('candidate',candidate)]:
        row=dict(name=name,auc=float(roc_auc_score(y,p)))
        row.update({f'fold_{f}':float(roc_auc_score(y[fold==f],p[fold==f])) for f in range(5)})
        rows.append(row)
    baseline,_,final=rows
    delta=final['auc']-baseline['auc']
    confirmation=fold!=0
    confirmation_delta=float(roc_auc_score(y[confirmation],candidate[confirmation])-roc_auc_score(y[confirmation],b[confirmation]))
    per_fold={str(f):final[f'fold_{f}']-baseline[f'fold_{f}'] for f in range(5)}
    improved=sum(v>0 for v in per_fold.values())
    passed=delta>=.00003 and confirmation_delta>0 and improved>=4
    feedback=json.loads((HERE/'user_feedback.json').read_text(encoding='utf-8'))
    metrics=dict(selection=selection,models=rows,delta_auc=delta,confirmation_delta=confirmation_delta,
                 fold_deltas=per_fold,improved_folds=improved,selected=passed,
                 public_score=None,current_public_best=feedback['public_score'],baseline_public_score=feedback['public_score'],
                 paired_auc=compare(y,b,candidate),
                 paired_auc_excluding_screening_fold=compare(y[confirmation],b[confirmation],candidate[confirmation]),
                 saved_model_checks=checks)
    args.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output/'predictions.npz',y=y,fold=fold,baseline_oof=b,baseline_test=r['baseline_test'],
                        refined_ebm_oof=oof,refined_ebm_test=pred,candidate_oof=candidate,candidate_test=candidate_test)
    pd.DataFrame(rows).to_csv(args.output/'metrics.csv',index=False)
    if passed:
        path=args.output/'submission_candidate.csv'
        pd.DataFrame(dict(id=r['test_id'],is_fraud=candidate_test)).to_csv(path,index=False)
        s=pd.read_csv(path)
        for filename in ['test.csv','sample_submission.csv']:
            expected=pd.read_csv(args.project/'data'/filename,usecols=['id'])
            assert s.id.equals(expected.id)
        assert s.id.is_unique and len(s)==299984
        assert s.is_fraud.between(0,1).all() and np.isfinite(s.is_fraud).all()
        metrics['submission']=dict(rows=len(s),sha256=sha(path),min=float(s.is_fraud.min()),max=float(s.is_fraud.max()))
    (args.output/'validation.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(json.dumps(metrics,indent=2),flush=True)

if __name__=='__main__':
    main()
