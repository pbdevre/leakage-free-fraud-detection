"""Recompute the paper's Holm-corrected bootstrap families with +1-corrected p-values (B = 1000).
Families: EC-SMOTE vs 7 imbalance methods per dataset; CS-HStack vs 4 baseline detectors per dataset.
Output: results/revA_families.csv"""
import os
import numpy as np, pandas as pd
import config as C, data
from metrics import holm
from stats_dependence_bootstrap import boot, avg
P = os.path.join(C.OUT_DIR, "preds")
out = os.path.join(C.OUT_DIR, "revA_families_raw.csv")
done = set(map(tuple, pd.read_csv(out)[["dataset","family","other"]].values)) if os.path.exists(out) else set()
rows = []
for ds in ["cc", "ieee", "paysim", "sparkov", "baf"]:
    y = data.get(ds)["yte"].astype(float)
    fam = {"EC-SMOTE vs": ("{ds}_hgb_ec_smote_{s}", [("none", "{ds}_hgb_none_{s}"), ("class weights", "{ds}_hgb_class_weights_{s}"),
            ("SMOTE", "{ds}_hgb_smote_{s}"), ("ADASYN", "{ds}_hgb_adasyn_{s}"), ("Borderline-SMOTE", "{ds}_hgb_borderline_{s}"),
            ("SMOTE-Tomek", "{ds}_hgb_smote_tomek_{s}"), ("SMOTE-ENN", "{ds}_hgb_smote_enn_{s}")]),
           "CS-HStack vs": ("o3_{ds}_cshstack_{s}", [("LR", "o3_{ds}_lr_{s}"), ("RF", "o3_{ds}_rf_{s}"),
            ("ET", "o3_{ds}_et_{s}"), ("HGB", "o3_{ds}_hgb_{s}")])}
    for fname, (ours, others) in fam.items():
        a = avg([os.path.join(P, ours.format(ds=ds, s=s) + ".npz") for s in C.SEEDS])
        res = []
        for nm, pat in others:
            if (ds, fname, nm) in done: continue
            b = avg([os.path.join(P, pat.format(ds=ds, s=s) + ".npz") for s in C.SEEDS])
            obs, lo, hi, p, _ = boot(y, a, b, "transaction")
            r = dict(dataset=ds, family=fname, other=nm, diff=obs, ci_low=lo, ci_high=hi, p=p)
            pd.DataFrame([r]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            print(ds, fname, nm, round(obs, 4), round(p, 3), flush=True)
R = pd.read_csv(out)
R["p_holm"] = np.nan
for k, idx in R.groupby(["dataset", "family"]).groups.items():
    R.loc[idx, "p_holm"] = holm(R.loc[idx, "p"].to_numpy())
R.to_csv(os.path.join(C.OUT_DIR, "revA_families.csv"), index=False)
