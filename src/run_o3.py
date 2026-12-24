"""Objective 3 (detection part): LR, RF, ET, HGB and CS-HStack on five datasets (Paper A).

    python run_o3.py                                # all detectors, all datasets, 5 seeds (resumes)
    python run_o3.py --detectors cshstack --seeds 0 1 2
HGB uses the tuned 'none' setting from O2 (results/o2_tuned.json); the EC-SMOTE base of
CS-HStack uses the tuned 'ec_smote' setting. Results: results/o3_runs.csv, results/preds/o3_*.npz
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import config as C
import data
import metrics as M
import models

DETECTORS = ["lr", "rf", "et", "hgb", "cshstack"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=C.DATASETS)
    ap.add_argument("--detectors", nargs="+", default=DETECTORS)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    a = ap.parse_args()
    os.makedirs(os.path.join(C.OUT_DIR, "preds"), exist_ok=True)
    out = os.path.join(C.OUT_DIR, "o3_runs.csv")
    tuned = json.load(open(os.path.join(C.OUT_DIR, "o2_tuned.json")))
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out)
        done = set(zip(d.dataset, d.detector, d.seed))
    for ds in a.datasets:
        todo = [(m, s) for m in a.detectors for s in a.seeds if (ds, m, s) not in done]
        if not todo:
            continue
        D = data.get(ds)
        hp = tuned.get(f"{ds}|hgb|none")
        ep = tuned.get(f"{ds}|hgb|ec_smote")
        print(f"[{ds}]", flush=True)
        for det, seed in todo:
            t0 = time.time()
            extra = {"cost_weight": np.nan, "meta_coef": ""}
            if det == "cshstack":
                m = models.CSHStack(seed, hp, ep).fit(D["Xtr"], D["ytr"], D["Xva"], D["yva"])
                extra = {"cost_weight": m.w_, "meta_coef": json.dumps(np.round(m.meta_.coef_[0], 4).tolist())}
                np.savez_compressed(os.path.join(C.OUT_DIR, "preds", f"o3_{ds}_cshstack_bases_{seed}.npz"),
                                    te=m.base_scores(D["Xte"]).astype(np.float32))
            elif det == "hgb":
                m = models.hgb(seed, hp).fit(D["Xtr"], D["ytr"])
            else:
                m = getattr(models, det)(seed).fit(D["Xtr"], D["ytr"])
            s_va = m.predict_proba(D["Xva"])[:, 1]
            s_te = m.predict_proba(D["Xte"])[:, 1]
            res = M.evaluate(D["yte"], s_te, D["yva"], s_va, D["budget"], D["amt_te"])
            row = dict(dataset=ds, detector=det, seed=seed, sec=round(time.time() - t0, 1), **res, **extra)
            pd.DataFrame([row]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            np.savez_compressed(os.path.join(C.OUT_DIR, "preds", f"o3_{ds}_{det}_{seed}.npz"),
                                s_te=s_te.astype(np.float32), s_va=s_va.astype(np.float32))
            print(f"  {det:9s} seed {seed}  PR-AUC {res['pr_auc']:.3f}  R@b {res['recall_at_budget']:.3f}  "
                  f"MCC {res['mcc']:.3f}  ({row['sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
