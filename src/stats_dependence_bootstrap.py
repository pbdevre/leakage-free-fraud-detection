"""Sensitivity of the uncertainty estimates to dependence between rows.

For the headline contrasts, the paired PR-AUC difference on seed-averaged test scores is
bootstrapped three ways (B = 1000 each):
  transaction : stratified resampling of rows (fraud and legitimate rows separately), as in the paper
  time block  : resampling of contiguous time blocks (CC 10 min, PaySim 1 step = 1 h,
                IEEE-CIS and Sparkov 1 day); BAF has no within-month timestamp, so not applicable
  account     : resampling of account clusters (Sparkov cc_num; IEEE-CIS card1 as a card proxy)
p-values use the +1 correction: p = 2 min(k_le + 1, k_ge + 1) / (B + 1)  (smallest value 0.002).
Holm correction is applied within each family (one family = one contrast type on one dataset
in the paper; here every row also reports the uncorrected p so the family can be rebuilt).
Output: results/revA_bootstrap.csv
"""
import os

import numpy as np
import pandas as pd

import config as C
import data
from metrics import _weighted_ap

P = os.path.join(C.OUT_DIR, "preds")
B = 1000


def avg(files):
    S = [np.load(f)["s_te"] for f in files if os.path.exists(f)]
    return np.mean(S, axis=0) if S else None


def meta(ds):
    tr, va, te, feats, ycol, _, _ = data.LOADERS[ds]()
    blocks, clusters = None, None
    if ds == "cc":
        blocks = (te["Time"].to_numpy() // 600).astype(int)
    elif ds == "ieee":
        blocks = (te["TransactionDT"].to_numpy() // 86400).astype(int)
        clusters = pd.factorize(te["card1"])[0]
    elif ds == "paysim":
        blocks = te["step"].to_numpy().astype(int)
    elif ds == "sparkov":
        blocks = (te["unix_time"].to_numpy() // 86400).astype(int)
        clusters = pd.factorize(te["cc_num"])[0]
    return te[ycol].to_numpy().astype(np.float64), blocks, clusters


def boot(y, a, b, kind, groups=None, seed=0):
    rng = np.random.default_rng(seed)
    oa, ob = np.argsort(-a, kind="mergesort"), np.argsort(-b, kind="mergesort")
    ya, yb = y[oa], y[ob]
    obs = _weighted_ap(ya, np.ones(len(y))) - _weighted_ap(yb, np.ones(len(y)))
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if groups is not None:
        g = pd.factorize(groups)[0]
        ng = g.max() + 1
    d = np.empty(B)
    for i in range(B):
        if kind == "transaction":
            w = np.zeros(len(y))
            w[pos] = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)))
            w[neg] = rng.multinomial(len(neg), np.full(len(neg), 1 / len(neg)))
        else:
            cnt = rng.multinomial(ng, np.full(ng, 1 / ng))
            w = cnt[g].astype(float)
        d[i] = _weighted_ap(ya, w[oa]) - _weighted_ap(yb, w[ob])
    p = min(1.0, 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (B + 1))
    return obs, np.quantile(d, 0.025), np.quantile(d, 0.975), p, (None if groups is None else ng)


def contrasts(ds, h2h):
    pre = lambda m: [os.path.join(P, f"{ds}_hgb_{m}_{s}.npz") for s in C.SEEDS]
    o3 = lambda m: [os.path.join(P, f"o3_{ds}_{m}_{s}.npz") for s in C.SEEDS]
    cmp_ = lambda m: [os.path.join(P, f"cmp_{ds}_{m}_{s}.npz") for s in C.SEEDS]
    out = [("EC-SMOTE vs no resampling", avg(pre("ec_smote")), avg(pre("none"))),
           ("EC-SMOTE vs SMOTE", avg(pre("ec_smote")), avg(pre("smote"))),
           ("CS-HStack vs HGB", avg(o3("cshstack")), avg(o3("hgb"))),
           ("CS-HStack vs RF", avg(o3("cshstack")), avg(o3("rf")))]
    strongest = h2h[h2h.dataset == ds].sort_values("ap_mean_per_seed", ascending=False).iloc[0]
    out.append((f"CS-HStack vs strongest published ({strongest.label})", avg(o3("cshstack")),
                avg(cmp_(strongest.pipeline))))
    return out


if __name__ == "__main__":
    import sys
    dsets = sys.argv[1:] or ["cc", "ieee", "paysim", "sparkov", "baf"]
    h2h = pd.read_csv(os.path.join(C.OUT_DIR, "revA_h2h.csv"))
    out = os.path.join(C.OUT_DIR, "revA_bootstrap.csv")
    for ds in dsets:
        y, blocks, clusters = meta(ds)
        for name, a, b in contrasts(ds, h2h):
            for kind, grp in (("transaction", None), ("time block", blocks), ("account", clusters)):
                if kind != "transaction" and grp is None:
                    continue
                obs, lo, hi, p, ng = boot(y, a, b, kind, grp)
                row = dict(dataset=ds, contrast=name, bootstrap=kind, n_groups=ng, diff=obs,
                           ci_low=lo, ci_high=hi, p=p, B=B)
                pd.DataFrame([row]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
                print(f"{ds:8s} {name[:45]:45s} {kind:11s} diff {obs:+.4f} [{lo:+.4f}, {hi:+.4f}] p={p:.3f}",
                      flush=True)
