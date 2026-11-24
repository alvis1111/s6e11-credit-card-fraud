"""One fixed class-conditional denoising experiment, with an identical shuffled-tag control."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[var] = "1"

import numpy as np
import pandas as pd
import torch
from scipy.special import logit, ndtri
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn

OUT = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "experiments/2026-11-23_aux_noflag_2fold/scripts"))
from evaluate_blend import main_oof, percentile

LEVELS = (.15, .50, .85)
GRID = (0., .005, .01, .025, .05, .10)
STEPS = 1200


class Encoder:
    def __init__(self, df, fit):
        self.fields = []
        for col in df:
            s = df[col].iloc[fit]
            if pd.api.types.is_numeric_dtype(s) and s.nunique() > 32:
                self.fields.append(("numeric", col, np.sort(s.to_numpy(dtype=float))))
            else:
                count = s.value_counts(sort=False)
                levels = pd.Index(count.index)
                p = np.r_[count.to_numpy(dtype=float)/len(s), 0.]
                scale = min(8., np.sqrt(len(p)/max(.05, 1.-np.dot(p,p))))
                self.fields.append(("category", col, (levels, p, scale)))

    def transform(self, df):
        cols, weights = [], []
        for kind, name, info in self.fields:
            if kind == "numeric":
                v = df[name].to_numpy(dtype=float)
                left = np.searchsorted(info,v,"left")
                right = np.searchsorted(info,v,"right")
                q = (left+right+1)/(2*(len(info)+1))
                cols.append(np.clip(ndtri(q),-3.5,3.5).astype(np.float32)[:,None])
                weights.append(1.)
            else:
                levels, p, scale = info
                idx = levels.get_indexer(df[name])
                block = np.zeros((len(df),len(p)),dtype=np.float32)
                block[np.arange(len(df)),idx] = 1.  # -1 is the reserved unknown level.
                block -= p.astype(np.float32)
                block *= scale
                cols.append(block)
                weights.extend([1./len(p)]*len(p))
        x = np.column_stack(cols)
        assert np.isfinite(x).all()
        return torch.from_numpy(x), torch.tensor(weights,dtype=torch.float32)/len(self.fields)


def make_net(d):
    return nn.Sequential(nn.Linear(d+2,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,d))


def predict(net, noisy, level, tag):
    return net(torch.cat((noisy,level,tag),dim=1))


def train_models(x,w,y,fit,f):
    torch.manual_seed(1403+f)
    d = x.shape[1]
    net, sham = make_net(d),make_net(d)
    sham.load_state_dict(net.state_dict())
    opts = [torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001) for model in (net,sham)]
    rng = np.random.default_rng(8451+f)
    pools = [fit[y[fit]==c] for c in (0,1)]
    tags = torch.cat((torch.zeros(128,1),torch.ones(128,1)))
    levels = torch.tensor(LEVELS)
    for _ in range(STEPS):
        ids = np.r_[rng.choice(pools[0],128,replace=False),rng.choice(pools[1],128,replace=False)]
        target = torch.randn((len(ids),d))
        level = levels[torch.randint(len(levels),(len(ids),1))]
        noisy = torch.sqrt(1-level)*x[ids] + torch.sqrt(level)*target
        placebo = tags[rng.permutation(len(ids))]
        for model,opt,tag in zip((net,sham),opts,(tags,placebo)):
            opt.zero_grad(set_to_none=True)
            output = predict(model,noisy,level,tag)
            loss = ((output-target).square()*w).sum(1).mean()
            loss.backward()
            opt.step()
    return (net.eval(),sham.eval())


@torch.inference_mode()
def score(models,x,w,idx,seed):
    # Identical corruption for both labels and both arms. Opposite noise draws
    # reduce variance. No true label enters either reconstruction at inference.
    gen = torch.Generator(device="cpu").manual_seed(seed)
    outputs = [np.empty(len(idx),dtype=np.float64) for model in models]
    for start in range(0,len(idx),2048):
        batch = idx[start:start+2048]
        rows = x[batch]
        tags = torch.cat((torch.zeros(len(batch),1),torch.ones(len(batch),1)))
        accum = [torch.zeros(len(batch)) for model in models]
        for level in LEVELS:
            t = torch.full((len(batch),1),level)
            draw = torch.randn(rows.shape,generator=gen)
            for eps in (draw,-draw):
                noisy = np.sqrt(1-level)*rows + np.sqrt(level)*eps
                inputs = torch.cat((torch.cat((noisy,noisy)),torch.cat((t,t)),tags),dim=1)
                for model,total in zip(models,accum):
                    pred0,pred1 = model(inputs).chunk(2,dim=0)
                    total += ((pred1-pred0)*(2*eps-pred0-pred1)*w).sum(1)
        for out,total in zip(outputs,accum):
            out[start:start+len(batch)] = total.numpy()/(2*len(LEVELS))
    assert all(np.isfinite(a).all() and np.std(a)>1e-7 for a in outputs)
    return outputs


def blend(b,z,weight):
    return (1-weight)*b+weight*z


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    data = ROOT/"data/playground-series-s6e11"
    df = pd.read_csv(data/"train.csv")
    ids,y = df.pop("id"),df.pop("is_fraud").to_numpy(dtype=int)
    assert len(y)==699960 and np.array_equal(ids,np.arange(len(y))) and not df.isna().any().any()
    fold = np.empty(len(y),int)
    for f,(_,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(ids,y)):
        fold[val]=f
    primary=main_oof(pd.DataFrame({"id":ids}),fold)
    primary_auc=float(roc_auc_score(y,primary))
    assert abs(primary_auc-.9527723622444482)<1e-9
    keys=("primary","denoiser","placebo")
    pooled={k:np.empty(len(y)) for k in keys}
    results,keepers=[],[]
    for f in range(5):
        val=np.flatnonzero(fold==f)
        cal=np.flatnonzero(fold==(f+1)%5)
        fit=np.flatnonzero((fold!=f)&(fold!=(f+1)%5))
        enc=Encoder(df,fit)
        x,w=enc.transform(df)
        models=train_models(x,w,y,fit,f)
        raw=score(models,x,w,np.r_[cal,val],3051+f)
        bc,bv=logit(percentile(primary[cal])),logit(percentile(primary[val]))
        pooled["primary"][val]=percentile(bv)
        record={"fold":f,"calibration_fold":(f+1)%5,"n_fit":len(fit),"n_fraud_fit":int(y[fit].sum()),
                "n_val":len(val),"primary":float(roc_auc_score(y[val],bv))}
        for k,values in zip(keys[1:],raw):
            zc,zv=[logit(percentile(a)) for a in np.split(values,[len(cal)])]
            weight=max(GRID,key=lambda a:roc_auc_score(y[cal],blend(bc,zc,a)))
            estimate=blend(bv,zv,weight)
            pooled[k][val]=percentile(estimate)
            record[k]={"weight":weight,"member_auc":float(roc_auc_score(y[val],zv)),
                       "blend_auc":float(roc_auc_score(y[val],estimate))}
            record[k]["delta"]=record[k]["blend_auc"]-record["primary"]
        results.append(record)
        keepers.append((models[0],fit,record["denoiser"]["weight"]))
        print(json.dumps(record),flush=True)
        del x,w,models,enc
    auc={k:float(roc_auc_score(y,s)) for k,s in pooled.items()}
    delta=auc["denoiser"]-auc["primary"]
    wins=sum(r["denoiser"]["delta"]>0 for r in results)
    passed=delta>=.00005 and wins>=4 and auc["denoiser"]>auc["placebo"]
    report=dict(primary_ref=58705235,primary_global_auc=primary_auc,rows=len(y),folds=results,
                auc=auc,delta=delta,wins=wins,passed=passed,placebo_delta=auc["placebo"]-auc["primary"],
                gate="pooled within-fold rank AUC gain >= 0.00005, >=4/5 improving folds and above matched shuffled-label arm",
                protocol="3 fit folds, 1 disjoint preblend calibration fold, 1 held out; rotated over 5; cached existing OOF baseline. CPU, one seed, no test scores used in selection.",
                steps_per_arm=STEPS,noise_variances=LEVELS,weight_grid=GRID,
                implementation="conditional Gaussian denoising of numeric rank-normal scores and standardized one-hot categories; column-balanced squared loss, not a full multinomial diffusion model",
                limitation="Previously reused development folds. An estimate of incremental ranking value, not an observed private leaderboard score.")
    if passed:
        test=pd.read_csv(data/"test.csv")
        test_id=test.pop("id")
        existing=pd.read_csv(ROOT/"final_selection/submission_cv_0.95393.csv")
        sample=pd.read_csv(ROOT/"data/sample_submission.csv")
        assert np.array_equal(existing.id,test_id) and np.array_equal(sample.id,test_id)
        assert test.columns.tolist()==df.columns.tolist()
        reference=logit(percentile(existing.is_fraud))
        estimates=[]
        for f,(model,fit,weight) in enumerate(keepers):
            xx,ww=Encoder(df,fit).transform(test)
            z,=score([model],xx,ww,np.arange(len(test)),6302+f)
            estimates.append(percentile(blend(reference,logit(percentile(z)),weight)))
        pred=np.mean(estimates,axis=0)
        path=OUT/"submission_denoising_candidate.csv"
        pd.DataFrame({"id":test_id,"is_fraud":pred}).to_csv(path,index=False)
        check=pd.read_csv(path)
        assert np.array_equal(check.id,sample.id) and len(check)==299984 and check.id.is_unique
        assert check.columns.tolist()==sample.columns.tolist() and check.is_fraud.between(0,1).all()
        report["candidate"]={"file":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    report["seconds"]=round(time.monotonic()-start,1)
    (OUT/"results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="folds"}),flush=True)


if __name__=="__main__":
    main()
