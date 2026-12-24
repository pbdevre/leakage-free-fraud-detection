"""Summarise Objective 3 detectors: PR-AUC table, recall at budget, bootstrap CS-HStack vs each detector."""
import os
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

import config as C
import data
import metrics as M


def main(n_boot=1000):
    R = pd.read_csv(os.path.join(C.OUT_DIR, "o3_runs.csv"))
    ds_order = [d for d in C.DATASETS if d in set(R.dataset)]
    L = ["# Objective 3 detectors, generated from o3_runs.csv", ""]
    for metric, title in [("pr_auc", "Test PR-AUC"), ("recall_at_budget", "Recall at review budget"), ("mcc", "MCC at validation-F1 threshold")]:
        mu = R.pivot_table(index="detector", columns="dataset", values=metric, aggfunc="mean")
        sd = R.pivot_table(index="detector", columns="dataset", values=metric, aggfunc="std")
        n = R.pivot_table(index="detector", columns="dataset", values="seed", aggfunc="count")
        L += [f"## {title} (mean ± sd over seeds)", "| Detector | " + " | ".join(ds_order) + " | Mean rank |", "|---|" + "---|" * (len(ds_order) + 1)]
        rk = mu[ds_order].rank(ascending=False)
        for m in mu.index:
            cells = ["–" if pd.isna(mu.loc[m, d]) else f"{mu.loc[m, d]:.3f} ± {0 if pd.isna(sd.loc[m, d]) else sd.loc[m, d]:.3f} (n={int(n.loc[m, d])})" for d in ds_order]
            L.append(f"| {m} | " + " | ".join(cells) + f" | {rk.loc[m].mean():.2f} |")
        if metric == "pr_auc":
            cm = mu[ds_order].dropna()
            if cm.shape[0] >= 3 and cm.shape[1] >= 2:
                st, p = friedmanchisquare(*[cm.loc[m].values for m in cm.index])
                L.append(f"\nFriedman: chi2 = {st:.2f}, p = {p:.4f}")
        L.append("")
    L += ["## Paired bootstrap: CS-HStack minus each detector (seed-averaged scores, Holm)", "| Dataset | Detector | ΔPR-AUC | 95% CI | p (Holm) |", "|---|---|---|---|---|"]
    for ds in ds_order:
        y = data.get(ds)["yte"]

        def avg(det):
            fs = [os.path.join(C.OUT_DIR, "preds", f"o3_{ds}_{det}_{s}.npz") for s in C.SEEDS]
            fs = [f for f in fs if os.path.exists(f)]
            return np.mean([np.load(f)["s_te"] for f in fs], 0) if fs else None

        ours = avg("cshstack")
        if ours is None:
            continue
        res = []
        for det in ["lr", "rf", "et", "hgb"]:
            s = avg(det)
            if s is not None:
                res.append((det, *M.paired_bootstrap(y, ours, s, n=n_boot)))
        for (det, dlt, ci, _), pa in zip(res, M.holm([r[3] for r in res])):
            L.append(f"| {ds} | {det} | {dlt:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | {pa:.3f} |")
    cw = R[R.detector == "cshstack"].groupby("dataset")["cost_weight"].agg(lambda s: s.value_counts().to_dict())
    L += ["", "## CS-HStack cost weight chosen on validation (count over seeds)", cw.to_string()]
    open(os.path.join(C.OUT_DIR, "o3_summary.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
