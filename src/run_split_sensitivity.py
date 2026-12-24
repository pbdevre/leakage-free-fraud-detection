"""Split sensitivity checks: tie handling and label delay.

1. PaySim tie-aligned split: the main split cuts by row position after a stable sort on `step`,
   so rows of the boundary steps (281 and 354) fall on both sides. Here every step is kept whole
   and goes to the split that holds most of its rows: train = steps 1-280, validation = 281-354,
   test = 355-743.
2. Label delay (embargo): fraud labels arrive late in practice. Validation rows from the last
   `delta` days before the test period are dropped, so every label used for training or for
   model selection is at least `delta` days old when the test period starts. Training rows
   closer than `delta` days to the end of the shortened validation period are dropped as well.
   Run on IEEE-CIS and Sparkov (real timestamps over several months) with delta = 7 and 30 days.

Models: tuned HGB (no resampling) and CS-HStack, five seeds, the same settings as the main run.
Output: results/split_sensitivity.csv

    python run_split_sensitivity.py [--seeds 0 1 2 3 4] [--detectors hgb cshstack]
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


def _pack(name, tr, va, te, feats, ycol, amtcol):
    ytr = tr[ycol].to_numpy().astype(np.int8)
    rng = np.random.default_rng(12345)
    legit = np.flatnonzero(ytr == 0)
    if len(legit) > C.MAX_TRAIN_LEGIT:
        keep = np.sort(np.concatenate([rng.choice(legit, C.MAX_TRAIN_LEGIT, replace=False),
                                       np.flatnonzero(ytr == 1)]))
        tr, ytr = tr.iloc[keep], ytr[keep]
    f32 = lambda d: d[feats].to_numpy(dtype=np.float32)
    yva = va[ycol].to_numpy().astype(np.int8)
    budget = C.FIXED_BUDGET.get(name.split("|")[0])
    if budget is None:
        budget = np.ceil(2 * yva.mean() / 0.0005) * 0.0005
    return dict(Xtr=f32(tr), ytr=ytr, Xva=f32(va), yva=yva, Xte=f32(te),
                yte=te[ycol].to_numpy().astype(np.int8),
                amt_te=te[amtcol].to_numpy(dtype=np.float64) if amtcol else None,
                budget=float(budget), n=(len(tr), len(va), len(te)),
                frauds=(int(ytr.sum()), int(yva.sum()), int(te[ycol].sum())))


def paysim_tie_aligned():
    tr, va, te, feats, ycol, amt, _ = data.load_paysim()
    df = pd.concat([tr, va, te])
    s1, s2 = 281, 355                      # boundary steps go wholly to validation
    return _pack("paysim", df[df.step < s1], df[(df.step >= s1) & (df.step < s2)],
                 df[df.step >= s2], feats, ycol, amt)


def embargo(name, delta_days):
    tr, va, te, feats, ycol, amt, _ = data.LOADERS[name]()
    if name == "ieee":
        tcol, unit = "TransactionDT", 86400.0
        tget = lambda d: d[tcol].to_numpy(dtype=float) / unit
    else:  # sparkov
        tget = lambda d: d["unix_time"].to_numpy(dtype=float) / 86400.0
    t_test0 = tget(te).min()
    va2 = va[tget(va) < t_test0 - delta_days]
    t_val_end = tget(va2).max() if len(va2) else tget(tr).max()
    tr2 = tr[tget(tr) < t_val_end - delta_days] if delta_days > 0 else tr
    return _pack(name, tr2, va2, te, feats, ycol, amt)


SETTINGS = {
    "paysim|tie_aligned": ("paysim", paysim_tie_aligned),
    "ieee|delay7": ("ieee", lambda: embargo("ieee", 7)),
    "ieee|delay30": ("ieee", lambda: embargo("ieee", 30)),
    "sparkov|delay7": ("sparkov", lambda: embargo("sparkov", 7)),
    "sparkov|delay30": ("sparkov", lambda: embargo("sparkov", 30)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--detectors", nargs="+", default=["hgb", "cshstack"])
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    a = ap.parse_args()
    out = os.path.join(C.OUT_DIR, "split_sensitivity.csv")
    tuned = json.load(open(os.path.join(C.OUT_DIR, "o2_tuned.json")))
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out)
        done = set(zip(d.setting, d.detector, d.seed))
    for key in a.settings:
        ds, make = SETTINGS[key]
        todo = [(m, s) for m in a.detectors for s in a.seeds if (key, m, s) not in done]
        if not todo:
            continue
        D = make()
        print(f"[{key}] rows train/val/test {D['n']} frauds {D['frauds']}", flush=True)
        hp, ep = tuned.get(f"{ds}|hgb|none"), tuned.get(f"{ds}|hgb|ec_smote")
        for det, seed in todo:
            t0 = time.time()
            if det == "cshstack":
                m = models.CSHStack(seed, hp, ep).fit(D["Xtr"], D["ytr"], D["Xva"], D["yva"])
            else:
                m = models.hgb(seed, hp).fit(D["Xtr"], D["ytr"])
            s_va, s_te = m.predict_proba(D["Xva"])[:, 1], m.predict_proba(D["Xte"])[:, 1]
            res = M.evaluate(D["yte"], s_te, D["yva"], s_va, D["budget"], D["amt_te"])
            row = dict(setting=key, dataset=ds, detector=det, seed=seed,
                       n_train=D["n"][0], n_val=D["n"][1], n_test=D["n"][2],
                       sec=round(time.time() - t0, 1), **res)
            pd.DataFrame([row]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            print(f"  {det:9s} seed {seed}  PR-AUC {res['pr_auc']:.4f}  ({row['sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
