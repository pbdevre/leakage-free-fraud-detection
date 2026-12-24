"""Recall over a range of operational review budgets (seed-averaged scores).
Budgets: 0.5x, 1x, 2x, 4x the paper's budget, plus the test fraud rate itself.
Output: results/revA_budgets.csv"""
import os
import numpy as np, pandas as pd
import config as C, data
P = os.path.join(C.OUT_DIR, "preds")
def avg(fs):
    S = [np.load(f)["s_te"] for f in fs if os.path.exists(f)]
    return np.mean(S, axis=0) if S else None
def recall_at(y, s, b):
    k = max(1, int(round(b * len(y))))
    top = np.argpartition(-s, k - 1)[:k]
    return y[top].sum() / y.sum(), k
rows = []
h2h = pd.read_csv(os.path.join(C.OUT_DIR, "revA_h2h.csv"))
for ds in ["cc", "ieee", "paysim", "sparkov", "baf"]:
    D = data.get(ds); y = D["yte"]; b0 = D["budget"]
    best = h2h[h2h.dataset == ds].sort_values("ap_mean_per_seed", ascending=False).iloc[0]
    models = {"CS-HStack": [f"o3_{ds}_cshstack_{s}.npz" for s in C.SEEDS],
              "HGB": [f"o3_{ds}_hgb_{s}.npz" for s in C.SEEDS],
              "RF": [f"o3_{ds}_rf_{s}.npz" for s in C.SEEDS],
              "HGB + class weights": [f"{ds}_hgb_class_weights_{s}.npz" for s in C.SEEDS],
              "HGB + EC-SMOTE": [f"{ds}_hgb_ec_smote_{s}.npz" for s in C.SEEDS],
              f"Strongest published: {best.label}": [f"cmp_{ds}_{best.pipeline}_{s}.npz" for s in C.SEEDS]}
    budgets = {"0.5x": 0.5 * b0, "1x": b0, "2x": 2 * b0, "4x": 4 * b0, "fraud rate": y.mean()}
    for name, fs in models.items():
        s = avg([os.path.join(P, f) for f in fs])
        if s is None: continue
        for bn, b in budgets.items():
            r, k = recall_at(y, s, b)
            rows.append(dict(dataset=ds, model=name, budget=bn, budget_share=b, k=k,
                             max_recall=min(1, k / y.sum()), recall=r))
R = pd.DataFrame(rows); R.to_csv(os.path.join(C.OUT_DIR, "revA_budgets.csv"), index=False)
print(R.pivot_table(index=["dataset", "model"], columns="budget", values="recall").round(3).to_string())
print(R[R.model == "HGB"].pivot_table(index="dataset", columns="budget", values="max_recall").round(3).to_string())
