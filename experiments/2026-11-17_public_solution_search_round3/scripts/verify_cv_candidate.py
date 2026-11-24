"""Verify goodpjw2008's CV-led file against this project's two final picks."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

S = "C:/Users/GEM07/AppData/Local/hermes/cache/scratch/k95432_out"
OLD = "C:/Users/GEM07/AppData/Local/hermes/cache/scratch/k95417_out"
sample = pd.read_csv("data/sample_submission.csv")
new = pd.read_csv(f"{S}/submission_cv.csv")
cur_pub = pd.read_csv("final_selection/submission_public_0.95424.csv")
cur_cv = pd.read_csv("final_selection/submission_cv_0.95285.csv")
older = None
step12 = pd.read_csv(f"{S}/submission_step12.csv")
step11 = pd.read_csv(f"{S}/submission_step11.csv")

for name, d in (("new_cv", new), ("cur_pub", cur_pub), ("cur_cv", cur_cv), ):
    ids_ok = len(d) == 299984 and bool((d.id.values == sample.id.values).all()) and bool(d.id.is_unique)
    finite = bool(np.isfinite(d.is_fraud).all()) and bool(d.is_fraud.between(0, 1).all())
    print(f"{name:12s} rows {len(d)} ids_ok {ids_ok} in_unit_interval {finite} "
          f"range [{d.is_fraud.min():.3e}, {d.is_fraud.max():.6f}]")

order_new = np.argsort(-new.is_fraud.values)
print()
for name, d in (("cur_cv", cur_cv), ("cur_pub", cur_pub), ("new_step12", step12), ("new_step11", step11)):
    r = spearmanr(new.is_fraud, d.is_fraud).statistic
    other = np.argsort(-d.is_fraud.values)
    t100 = len(set(order_new[:100]) & set(other[:100]))
    t500 = len(set(order_new[:500]) & set(other[:500]))
    print(f"new_cv vs {name:13s} spearman {r:.6f}  top100 {t100}  top500 {t500}")

print()
print("new_cv summary: mean %.6f  p50 %.6f  p99 %.4f" % (new.is_fraud.mean(), new.is_fraud.median(),
                                                         new.is_fraud.quantile(0.99)))
