"""Summarise Objective 2 runs: tables, significance tests, attribution drift.

Writes results/o2_summary.md and CSV tables.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, friedmanchisquare

import config as C
import data
import metrics as M

OURS = "ec_smote"


def main(model="hgb", n_boot=1000):
    R = pd.read_csv(os.path.join(C.OUT_DIR, "o2_runs.csv"))
    R = R[R.model == model]
    I = pd.read_csv(os.path.join(C.OUT_DIR, "o2_importance.csv"))
    I = I[I.model == model]
    cols = ["pr_auc", "recall_at_budget", "precision_at_budget", "mcc", "f1", "roc_auc", "dollar_recall_at_budget"]
    g = R.groupby(["dataset", "method"])[cols].agg(["mean", "std"]).round(3)
    g.to_csv(os.path.join(C.OUT_DIR, f"o2_{model}_table_all.csv"))
    pr = R.pivot_table(index="method", columns="dataset", values="pr_auc", aggfunc="mean").round(3)
    sd = R.pivot_table(index="method", columns="dataset", values="pr_auc", aggfunc="std").round(3)
    nseed = R.pivot_table(index="method", columns="dataset", values="seed", aggfunc="count")
    pr.to_csv(os.path.join(C.OUT_DIR, f"o2_{model}_prauc.csv"))

    lines = [f"# Objective 2 results ({model.upper()}), generated from o2_runs.csv", ""]
    lines.append("## Test PR-AUC, mean ± sd over seeds")
    ds_order = [d for d in C.DATASETS if d in pr.columns]
    lines.append("| Method | " + " | ".join(ds_order) + " | Mean rank |")
    lines.append("|---|" + "---|" * (len(ds_order) + 1))
    ranks = pr[ds_order].rank(ascending=False)
    for m in pr.index:
        cells = [f"{pr.loc[m, d]:.3f} ± {0 if pd.isna(sd.loc[m, d]) else sd.loc[m, d]:.3f} (n={int(nseed.loc[m, d]) if not pd.isna(nseed.loc[m, d]) else 0})"
                 if not pd.isna(pr.loc[m, d]) else "–" for d in ds_order]
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {ranks.loc[m].mean():.2f} |")

    complete = pr[ds_order].dropna()
    if complete.shape[0] >= 3 and complete.shape[1] >= 2:
        stat, p = friedmanchisquare(*[complete.loc[m].values for m in complete.index])
        lines += ["", f"Friedman test across datasets ({complete.shape[1]} datasets, {complete.shape[0]} methods): chi2 = {stat:.2f}, p = {p:.4f}"]

    # recall at budget table
    rb = R.pivot_table(index="method", columns="dataset", values="recall_at_budget", aggfunc="mean").round(3)
    lines += ["", "## Recall at review budget (mean over seeds)", "| Method | " + " | ".join(ds_order) + " |", "|---|" + "---|" * len(ds_order)]
    for m in rb.index:
        lines.append(f"| {m} | " + " | ".join(f"{rb.loc[m, d]:.3f}" if d in rb and not pd.isna(rb.loc[m, d]) else "–" for d in ds_order) + " |")

    # paired bootstrap: EC-SMOTE vs every other method, seed-averaged scores, Holm-corrected
    lines += ["", f"## Paired bootstrap: {OURS} minus each method (seed-averaged test scores, {n_boot} resamples, Holm)",
              "| Dataset | Method | ΔPR-AUC | 95% CI | p (Holm) |", "|---|---|---|---|---|"]
    for ds in ds_order:
        D = data.get(ds)
        y = D["yte"]

        def avg_scores(meth):
            fs = [os.path.join(C.OUT_DIR, "preds", f"{ds}_{model}_{meth}_{s}.npz") for s in C.SEEDS]
            fs = [f for f in fs if os.path.exists(f)]
            return np.mean([np.load(f)["s_te"] for f in fs], axis=0) if fs else None

        ours = avg_scores(OURS)
        if ours is None:
            continue
        others = [m for m in pr.index if m != OURS]
        res = []
        for m in others:
            sm = avg_scores(m)
            if sm is not None:
                res.append((m, *M.paired_bootstrap(y, ours, sm, n=n_boot)))
        adj = M.holm([r[3] for r in res])
        for (m, d, ci, _), pa in zip(res, adj):
            lines.append(f"| {ds} | {m} | {d:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | {pa:.3f} |")

    # attribution drift: Spearman of permutation importance vs no resampling, same seed
    lines += ["", "## Attribution drift vs no resampling (Spearman ρ of permutation importance, mean over seeds)",
              "| Method | " + " | ".join(ds_order) + " |", "|---|" + "---|" * len(ds_order)]
    drift = {}
    for ds in ds_order:
        Id = I[I.dataset == ds].pivot_table(index=["method", "seed"], columns="feature", values="importance")
        for m in pr.index:
            rhos = []
            for s in C.SEEDS:
                if (m, s) in Id.index and ("none", s) in Id.index:
                    rhos.append(spearmanr(Id.loc[(m, s)].values, Id.loc[("none", s)].values).statistic)
            drift[(m, ds)] = np.nanmean(rhos) if rhos else np.nan
    for m in pr.index:
        lines.append(f"| {m} | " + " | ".join("–" if pd.isna(drift[(m, d)]) else f"{drift[(m, d)]:.2f}" for d in ds_order) + " |")

    # EC-SMOTE filter statistics
    ec = R[R.method == OURS]
    if len(ec):
        info = pd.json_normalize(ec["info"].apply(eval))
        info["dataset"] = ec["dataset"].values
        lines += ["", "## EC-SMOTE filter statistics (mean over seeds)", "",
                  info.groupby("dataset")[[c for c in ["F1_pass", "F2_pass", "rejection_rate", "synthetic"] if c in info]].mean().round(3).to_string()]
    open(os.path.join(C.OUT_DIR, f"o2_{model}_summary.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "hgb")
