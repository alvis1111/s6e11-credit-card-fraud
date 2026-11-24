"""Paired DeLong-style AUC uncertainty using empirical positive/negative placement."""
import numpy as np
from scipy.stats import norm


def placements(y, p):
    positive = p[y == 1]
    negative = p[y == 0]
    sn = np.sort(negative)
    sp = np.sort(positive)
    v_pos = (np.searchsorted(sn, positive, side='left') + np.searchsorted(sn, positive, side='right')) / (2 * len(negative))
    v_neg = 1 - (np.searchsorted(sp, negative, side='left') + np.searchsorted(sp, negative, side='right')) / (2 * len(positive))
    return v_pos, v_neg


def compare(y, baseline, candidate):
    bp, bn = placements(y, baseline)
    cp, cn = placements(y, candidate)
    diff = float(cp.mean() - bp.mean())
    se = float(np.sqrt(np.var(cp-bp, ddof=1)/len(bp) + np.var(cn-bn, ddof=1)/len(bn)))
    return dict(delta_auc=diff, standard_error=se, interval_95=[diff-1.96*se,diff+1.96*se], two_sided_p=float(2*norm.sf(abs(diff)/se)) if se else None, note='Paired sample uncertainty only; does not include model selection or overlapping training-fold dependence.')
