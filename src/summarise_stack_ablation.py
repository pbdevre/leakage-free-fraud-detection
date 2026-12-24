"""Summarise the CS-HStack ablation: PR-AUC by variant, calibration, latency and realised costs.

Realised cost: for a cost ratio c (a missed fraud costs c times a false alarm), the alert threshold is
chosen on validation scores to minimise c*FN + FP, then applied once to the test scores; the table
reports the test cost per 1,000 transactions. Computed for tuned HGB (saved O3 predictions) and the
ablation variants, mean over seeds. Output: results/stack_ablation_summary.csv, stack_cost.csv
"""
import os

import numpy as np
import pandas as pd

import config as C
import data

P = os.path.join(C.OUT_DIR, "preds")
A = pd.read_csv(os.path.join(C.OUT_DIR, "stack_ablation.csv")).drop_duplicates(["dataset", "seed", "variant"], keep="last")
order = ["stack_full", "stack_w1", "mean_logit", "mean_prob", "stack_no_ec", "stack_no_hgb", "stack_no_et", "stack_no_lr"]
DS = ["cc", "ieee", "paysim", "sparkov", "baf"]

g = A.groupby(["variant", "dataset"]).agg(pr_auc=("pr_auc", "mean"), sd=("pr_auc", "std"), n=("seed", "count"),
                                          brier=("brier", "mean"), ece=("ece", "mean")).reset_index()
g.to_csv(os.path.join(C.OUT_DIR, "stack_ablation_summary.csv"), index=False)
print("PR-AUC (mean over seeds)")
print(g.pivot(index="variant", columns="dataset", values="pr_auc").reindex(order)[DS].round(4).to_string())
print("\nn seeds:", g.pivot(index="variant", columns="dataset", values="n").loc["stack_full", DS].to_dict())
# paired differences vs full stack, by seed
full = A[A.variant == "stack_full"].set_index(["dataset", "seed"]).pr_auc
rows = []
for v in order[1:]:
    x = A[A.variant == v].set_index(["dataset", "seed"]).pr_auc
    d = (x - full).dropna().groupby(level=0).agg(["mean", "std", "count"])
    for ds in d.index:
        rows.append(dict(variant=v, dataset=ds, diff_vs_full=d.loc[ds, "mean"], sd=d.loc[ds, "std"], n=d.loc[ds, "count"]))
D = pd.DataFrame(rows)
print("\nPaired difference vs full stack (variant - full), mean over seeds")
print(D.pivot(index="variant", columns="dataset", values="diff_vs_full").reindex(order[1:])[DS].round(4).to_string())
print("\nCalibration (Brier / ECE) of full stack vs HGB")
lat = A[A.variant == "stack_full"].groupby("dataset")[["score_ms_per_1000_stack", "score_ms_per_1000_hgb", "fit_sec_all"]].mean()
print("\nLatency (ms per 1,000 transactions) and fit time (s)\n", lat.round(1).to_string())


def best_thr_cost(yv, sv, yt, st, c):
    o = np.argsort(-sv)
    ys = yv[o]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    fn = ys.sum() - tp
    cost = c * fn + fp
    k = int(np.argmin(np.concatenate([[c * ys.sum()], cost])))
    thr = np.inf if k == 0 else sv[o][k - 1]
    pred = st >= thr
    return (c * ((yt == 1) & ~pred).sum() + ((yt == 0) & pred).sum()) / len(yt) * 1000


crow = []
for ds in DS:
    D_ = data.get(ds)
    yv, yt = D_["yva"], D_["yte"]
    for c in (5, 20, 100):
        for name, pref in [("HGB", "o3_{ds}_hgb_{s}"), ("CS-HStack (full)", "abl_{ds}_stack_full_{s}"),
                           ("Stack w = 1", "abl_{ds}_stack_w1_{s}"), ("Mean of logits", "abl_{ds}_mean_logit_{s}")]:
            vals = []
            for s in C.SEEDS:
                f = os.path.join(P, pref.format(ds=ds, s=s) + ".npz")
                if os.path.exists(f):
                    z = np.load(f)
                    vals.append(best_thr_cost(yv, z["s_va"], yt, z["s_te"], c))
            if vals:
                crow.append(dict(dataset=ds, cost_ratio=c, model=name, cost_per_1000=np.mean(vals), n=len(vals)))
Ct = pd.DataFrame(crow)
Ct.to_csv(os.path.join(C.OUT_DIR, "stack_cost.csv"), index=False)
print("\nRealised test cost per 1,000 transactions (threshold chosen on validation)")
print(Ct.pivot_table(index=["cost_ratio", "model"], columns="dataset", values="cost_per_1000").round(2)[DS].to_string())
H = []
for ds in DS:
    D_ = data.get(ds)
    for s in C.SEEDS:
        f = os.path.join(P, f"o3_{ds}_hgb_{s}.npz")
        if os.path.exists(f):
            from sklearn.metrics import brier_score_loss
            from run_stack_ablation import ece
            st = np.load(f)["s_te"]
            H.append(dict(dataset=ds, brier=brier_score_loss(D_["yte"], st), ece=ece(D_["yte"], st)))
H = pd.DataFrame(H).groupby("dataset").mean()
F = g[g.variant == "stack_full"].set_index("dataset")[["brier", "ece"]]
print(pd.concat({"HGB": H, "CS-HStack": F}, axis=1).loc[DS].round(5).to_string())
