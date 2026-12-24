"""Summarise results/repro_v2_runs.csv (Table 3, effects table, seed-level file).

Outputs (in results/):
  repro_v2_table3.csv    mean and sd over seeds, per pipeline x level x threshold
  repro_v2_effects.csv   paired effects by seed: pre-split (L1-L2), balanced test (L2b-L2),
                         time split (L2-L3), synthetic test rows (L0-L1); mean, 95% t-CI, seed values
  repro_v2_seedlevel.csv every seed-level value (for the supplement)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import config as C

src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(C.OUT_DIR, "repro_v2_runs.csv")
d = pd.read_csv(src)
d = d.drop_duplicates(["pipeline", "level", "seed", "threshold"], keep="last")
metrics = ["accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc"]

t3 = (d.groupby(["pipeline", "dataset", "level", "threshold"])[metrics + ["test_fraud_share"]]
        .agg(["mean", "std", "count"]))
t3.columns = [f"{a}_{b}" for a, b in t3.columns]
t3 = t3.reset_index()
t3.to_csv(os.path.join(C.OUT_DIR, "repro_v2_table3.csv"), index=False)

EFFECTS = {"pre-split resampling (L1 - L2)": ("L1", "L2"),
           "balanced test (L2b - L2)": ("L2b", "L2"),
           "random vs time split (L2 - L3)": ("L2", "L3"),
           "synthetic rows in test (L0 - L1)": ("L0", "L1"),
           "total contaminated vs time (L0 - L3)": ("L0", "L3")}
rows = []
for (p, thr), g in d.groupby(["pipeline", "threshold"]):
    for eff, (a, b) in EFFECTS.items():
        for m in ("f1", "pr_auc"):
            A = g[g.level == a].set_index("seed")[m]
            B = g[g.level == b].set_index("seed")[m]
            s = A.index.intersection(B.index)
            if len(s) == 0:
                continue
            diff = (A[s] - B[s]).to_numpy()
            n = len(diff)
            mean = diff.mean()
            if n > 1:
                half = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
            else:
                half = np.nan
            rows.append(dict(pipeline=p, threshold=thr, effect=eff, metric=m, n_seeds=n,
                             mean_diff=mean, ci_low=mean - half, ci_high=mean + half,
                             mean_a=A[s].mean(), mean_b=B[s].mean(),
                             rel_change_vs_b=(mean / B[s].mean()) if B[s].mean() else np.nan,
                             seed_values=";".join(f"{x:.3f}" for x in diff)))
eff = pd.DataFrame(rows)
eff.to_csv(os.path.join(C.OUT_DIR, "repro_v2_effects.csv"), index=False)
d.sort_values(["pipeline", "level", "threshold", "seed"]).to_csv(
    os.path.join(C.OUT_DIR, "repro_v2_seedlevel.csv"), index=False)

# short console view
v = t3[t3.threshold == "0.5"].pivot_table(index="pipeline", columns="level", values="f1_mean")
print("F1 at threshold 0.5 (mean over seeds)\n", v.round(3).to_string())
v = t3[t3.threshold == "validation"].pivot_table(index="pipeline", columns="level", values="f1_mean")
print("\nF1 at validation threshold\n", v.round(3).to_string())
print("\nEffects on F1 (threshold 0.5)")
print(eff[(eff.metric == "f1") & (eff.threshold == "0.5")][
    ["pipeline", "effect", "n_seeds", "mean_diff", "ci_low", "ci_high"]].round(3).to_string(index=False))
