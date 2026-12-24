"""Summarise compare_v2_runs.csv against CS-HStack.

For each dataset, pipeline and version (doc / tuned / grid): mean per-seed AP, AP of seed-averaged
scores, and the paired bootstrap of CS-HStack minus pipeline on seed-averaged scores
(stratified, B = 1000, +1-corrected p-values), Holm-corrected within each dataset and version family.
CS-HStack scores are read from results/preds/o3_<ds>_cshstack_<seed>.npz (run run_o3.py first if missing).
Output: results/compare_v2_summary.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import config as C
import data
from metrics import _weighted_ap, holm

P = os.path.join(C.OUT_DIR, "preds")


def boot(y, a, b, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    y = y.astype(float)
    oa, ob = np.argsort(-a, kind="mergesort"), np.argsort(-b, kind="mergesort")
    ya, yb = y[oa], y[ob]
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = np.empty(B)
    for i in range(B):
        w = np.zeros(len(y))
        w[pos] = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)))
        w[neg] = rng.multinomial(len(neg), np.full(len(neg), 1 / len(neg)))
        d[i] = _weighted_ap(ya, w[oa]) - _weighted_ap(yb, w[ob])
    p = min(1.0, 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (B + 1))
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), p


R = pd.read_csv(os.path.join(C.OUT_DIR, "compare_v2_runs.csv"))
rows = []
for ds in R.dataset.unique():
    y = data.get(ds)["yte"]
    cs = [np.load(os.path.join(P, f"o3_{ds}_cshstack_{s}.npz"))["s_te"] for s in C.SEEDS
          if os.path.exists(os.path.join(P, f"o3_{ds}_cshstack_{s}.npz"))]
    if not cs:
        print(f"[{ds}] CS-HStack predictions missing: run  python run_o3.py --datasets {ds} --detectors cshstack")
        continue
    cs_mean = np.mean(cs, 0)
    cs_ps = np.mean([average_precision_score(y, s) for s in cs])
    for (pl, ver), g in R[R.dataset == ds].groupby(["pipeline", "version"]):
        S = [np.load(os.path.join(P, f"cmp2_{ds}_{pl}_{ver}_{s}.npz"))["s_te"] for s in sorted(g.seed)]
        sm = np.mean(S, 0)
        lo, hi, p = boot(y, cs_mean, sm)
        rows.append(dict(dataset=ds, pipeline=pl, version=ver, n_seeds=len(S),
                         ap_mean_per_seed=g.pr_auc.mean(), ap_sd=g.pr_auc.std(),
                         ap_of_mean_scores=average_precision_score(y, sm),
                         cshstack_ap_mean_per_seed=cs_ps, cshstack_ap_of_mean_scores=average_precision_score(y, cs_mean),
                         diff_seedavg=average_precision_score(y, cs_mean) - average_precision_score(y, sm),
                         ci_low=lo, ci_high=hi, p=p, params=g.params.iloc[0]))
        print(f"{ds:8s} {pl:14s} {ver:5s} AP {g.pr_auc.mean():.4f}  CS-HStack - it {rows[-1]['diff_seedavg']:+.4f} p={p:.3f}", flush=True)
S = pd.DataFrame(rows)
S["p_holm"] = np.nan
for (ds, ver), idx in S.groupby(["dataset", "version"]).groups.items():
    S.loc[idx, "p_holm"] = holm(S.loc[idx, "p"].to_numpy())
S["result"] = np.where(S.p_holm < 0.05, np.where(S.diff_seedavg > 0, "CS-HStack better", "CS-HStack worse"),
                       "no significant difference")
S.to_csv(os.path.join(C.OUT_DIR, "compare_v2_summary.csv"), index=False)
print(S.groupby(["version", "result"]).size())
