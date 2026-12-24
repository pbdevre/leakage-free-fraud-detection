"""Stricter entity holdout on IEEE-CIS, following the pseudo-entity definition of Kang and Kim (2026).
Pseudo-entity = card1 + card2 + addr1 + P_emaildomain (raw values). Test rows whose pseudo-entity
already appears in the training or validation split are removed; models are NOT retrained, so this
is a stress test of the saved test scores on unseen entities. PR-AUC on seed-averaged scores and
mean per-seed AP. Output: results/revA_entity_holdout.csv"""
import os
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
import config as C, data
P = os.path.join(C.OUT_DIR, "preds")
cols = ["TransactionDT", "card1", "card2", "card6", "addr1", "P_emaildomain", "isFraud"]
df = pd.read_csv(os.path.join(C.DATA_DIR, "ieee", "train_transaction.csv"), usecols=cols)
df = df[df.card6 == "credit"].copy()
tr, va, te = data._chrono_split(df, "TransactionDT")
key = lambda d: d.card1.astype(str) + "|" + d.card2.astype(str) + "|" + d.addr1.astype(str) + "|" + d.P_emaildomain.astype(str)
seen = set(key(tr)) | set(key(va))
mask = ~key(te).isin(seen).to_numpy()
y = te.isFraud.to_numpy()
print(f"unseen-entity test rows: {mask.sum():,} of {len(y):,}; frauds {y[mask].sum()} of {y.sum()} "
      f"(fraud rate {y[mask].mean()*100:.2f}% vs {y.mean()*100:.2f}%)")
h2h = pd.read_csv(os.path.join(C.OUT_DIR, "revA_h2h.csv"))
models = {"CS-HStack": "o3_ieee_cshstack", "HGB": "o3_ieee_hgb", "RF": "o3_ieee_rf",
          "HGB + EC-SMOTE": "ieee_hgb_ec_smote", "HGB + class weights": "ieee_hgb_class_weights"}
for r in h2h[h2h.dataset == "ieee"].itertuples():
    models[r.label] = f"cmp_ieee_{r.pipeline}"
rows = []
for name, pre in models.items():
    S = [np.load(os.path.join(P, f"{pre}_{s}.npz"))["s_te"] for s in C.SEEDS if os.path.exists(os.path.join(P, f"{pre}_{s}.npz"))]
    if not S: continue
    for sub, m in (("all test rows", np.ones(len(y), bool)), ("unseen entities", mask)):
        rows.append(dict(model=name, subset=sub, n=int(m.sum()), frauds=int(y[m].sum()),
                         ap_mean_per_seed=np.mean([average_precision_score(y[m], s[m]) for s in S]),
                         ap_of_mean_scores=average_precision_score(y[m], np.mean(S, 0)[m])))
R = pd.DataFrame(rows); R.to_csv(os.path.join(C.OUT_DIR, "revA_entity_holdout.csv"), index=False)
print(R.pivot_table(index="model", columns="subset", values="ap_mean_per_seed").round(4).sort_values("unseen entities", ascending=False).to_string())
