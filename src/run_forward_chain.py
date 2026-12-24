"""Forward-chaining (rolling-origin) sensitivity check.

Two earlier origins are added to the main split, each with the same train / validation / test
roles and with every encoder, imputer and model refitted on that origin's training part:
  BAF      : origin A = months 0-3 / 4 / 5 ; origin B = months 0-4 / 5 / 6 ; main = 0-5 / 6 / 7
  IEEE-CIS : origin A = 0-20% / 20-40% / 40-60% ; origin B = 0-40% / 40-60% / 60-80% (time order);
             main = 0-60% / 60-80% / 80-100%
Detectors: tuned HGB (no resampling) and CS-HStack, same settings as the main run.
Output: results/forward_chain.csv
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
from run_foldwise_check import encode, cap


def baf_origin(o):
    df = pd.read_csv(os.path.join(C.DATA_DIR, "baf", "Base.csv"))
    last = {"A": 3, "B": 4}[o]
    tr, va, te = df[df.month <= last], df[df.month == last + 1], df[df.month == last + 2]
    cat = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
    num = [c for c in df.columns if c not in set(cat) | {"fraud_bool", "month", "device_fraud_count"}]
    return tr, va, te, cat, num, "fraud_bool", []


def ieee_origin(o):
    df = pd.read_csv(os.path.join(C.DATA_DIR, "ieee", "train_transaction.csv"), usecols=data.IEEE_COLS)
    df = df[df["card6"] == "credit"].copy()
    df["hour"] = (df["TransactionDT"] // 3600) % 24
    df["log_amt"] = np.log1p(df["TransactionAmt"])
    df = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    n = len(df)
    a, b, c = {"A": (0.2, 0.4, 0.6), "B": (0.4, 0.6, 0.8)}[o]
    tr, va, te = df.iloc[:int(n * a)], df.iloc[int(n * a):int(n * b)], df.iloc[int(n * b):int(n * c)]
    cat = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"] + [f"M{i}" for i in range(1, 10)]
    num = [x for x in data.IEEE_COLS if x not in cat + ["TransactionID", "TransactionDT", "isFraud",
                                                       "TransactionAmt"]] + ["hour", "log_amt"]
    return tr, va, te, cat, num, "isFraud", ["card6"]


ORIGINS = {"baf": baf_origin, "ieee": ieee_origin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ieee", "baf"])
    ap.add_argument("--origins", nargs="+", default=["A", "B"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    tuned = json.load(open(os.path.join(C.OUT_DIR, "o2_tuned.json")))
    out = os.path.join(C.OUT_DIR, "forward_chain.csv")
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out)
        done = set(zip(d.dataset, d.origin, d.detector, d.seed))
    for ds in a.datasets:
        hp, ep = tuned.get(f"{ds}|hgb|none"), tuned.get(f"{ds}|hgb|ec_smote")
        for o in a.origins:
            tr, va, te, cat, num, ycol, drop = ORIGINS[ds](o)
            tr = cap(tr, ycol)
            Xtr, (Xva, Xte) = encode(tr, [va, te], cat, num, drop)
            y, yva, yte = (d[ycol].to_numpy().astype(np.int8) for d in (tr, va, te))
            budget = C.FIXED_BUDGET.get(ds) or float(np.ceil(2 * yva.mean() / 0.0005) * 0.0005)
            print(f"[{ds} origin {o}] train {len(y):,} ({y.sum():,})  val {len(yva):,}  test {len(yte):,} ({yte.mean()*100:.2f}%)", flush=True)
            for det in ("hgb", "cshstack"):
                for seed in a.seeds:
                    if (ds, o, det, seed) in done:
                        continue
                    t0 = time.time()
                    m = (models.CSHStack(seed, hp, ep).fit(Xtr, y, Xva, yva) if det == "cshstack"
                         else models.hgb(seed, hp).fit(Xtr, y))
                    s_va, s_te = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
                    res = M.evaluate(yte, s_te, yva, s_va, budget)
                    row = dict(dataset=ds, origin=o, detector=det, seed=seed, sec=round(time.time() - t0, 1), **res)
                    pd.DataFrame([row]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
                    print(f"  {det:9s} seed {seed} PR-AUC {res['pr_auc']:.4f} ({row['sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
