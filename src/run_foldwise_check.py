"""Fold-wise preprocessing check for CS-HStack.

In the main runs, the label-free frequency encoders and median imputers are fitted once on the
whole training split, and the two out-of-fold (OOF) folds of CS-HStack are cut afterwards.
Resampling and EC-SMOTE already run inside each base learner's training fold.
Here every step is refitted inside each fold: encoders, imputers and missing-value indicators
are fitted on the fold's training part only and applied to the held-out part, then the base
learners (with EC-SMOTE inside ECHGB, and the scaler inside the LR pipeline) are trained and the
held-out part is scored. The meta-learner is trained on these OOF scores; the base learners are
then refitted on the full training split exactly as in the main run.

Run on IEEE-CIS (the dataset with imputation and the most categorical fields) and BAF.
Output: results/foldwise_check.csv
    python run_foldwise_check.py [--datasets ieee baf] [--seeds 0 1 2 3 4]
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

import config as C
import data
import metrics as M
import models
from models import _logit


def raw_ieee():
    df = pd.read_csv(os.path.join(C.DATA_DIR, "ieee", "train_transaction.csv"), usecols=data.IEEE_COLS)
    df = df[df["card6"] == "credit"].copy()
    df["hour"] = (df["TransactionDT"] // 3600) % 24
    df["log_amt"] = np.log1p(df["TransactionAmt"])
    tr, va, te = data._chrono_split(df, "TransactionDT")
    cat = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"] + [f"M{i}" for i in range(1, 10)]
    num = [c for c in data.IEEE_COLS if c not in cat + ["TransactionID", "TransactionDT", "isFraud",
                                                         "TransactionAmt"]] + ["hour", "log_amt"]
    return tr.copy(), va.copy(), te.copy(), cat, num, "isFraud", ["card6"]


def raw_baf():
    df = pd.read_csv(os.path.join(C.DATA_DIR, "baf", "Base.csv"))
    tr, va, te = df[df.month <= 5].copy(), df[df.month == 6].copy(), df[df.month == 7].copy()
    cat = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
    num = [c for c in df.columns if c not in set(cat) | {"fraud_bool", "month", "device_fraud_count"}]
    return tr, va, te, cat, num, "fraud_bool", []


RAW = {"ieee": raw_ieee, "baf": raw_baf}


def encode(fit_df, apply_dfs, cat, num, drop):
    """Fit frequency encoders and median imputers on fit_df only; return matrices."""
    fit_df = fit_df.copy()
    apply_dfs = [d.copy() for d in apply_dfs]
    data._freq_encode(fit_df, apply_dfs, cat)
    added = data._impute(fit_df, apply_dfs, num) if num else []
    feats = [c for c in cat + num + added if c not in drop]
    f32 = lambda d: d[feats].to_numpy(dtype=np.float32)
    return f32(fit_df), [f32(d) for d in apply_dfs]


def cap(tr, ycol):
    y = tr[ycol].to_numpy()
    legit = np.flatnonzero(y == 0)
    if len(legit) <= C.MAX_TRAIN_LEGIT:
        return tr
    rng = np.random.default_rng(12345)
    keep = np.sort(np.concatenate([rng.choice(legit, C.MAX_TRAIN_LEGIT, replace=False),
                                   np.flatnonzero(y == 1)]))
    return tr.iloc[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ieee", "baf"])
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    a = ap.parse_args()
    tuned = json.load(open(os.path.join(C.OUT_DIR, "o2_tuned.json")))
    out = os.path.join(C.OUT_DIR, "foldwise_check.csv")
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out)
        done = set(zip(d.dataset, d.seed))
    for ds in a.datasets:
        tr, va, te, cat, num, ycol, drop = RAW[ds]()
        tr = cap(tr, ycol).reset_index(drop=True)
        y = tr[ycol].to_numpy().astype(np.int8)
        yva = va[ycol].to_numpy().astype(np.int8)
        yte = te[ycol].to_numpy().astype(np.int8)
        Xtr, (Xva, Xte) = encode(tr, [va, te], cat, num, drop)      # full-split encoding (main run)
        hp, ep = tuned.get(f"{ds}|hgb|none"), tuned.get(f"{ds}|hgb|ec_smote")
        budget = C.FIXED_BUDGET.get(ds) or float(np.ceil(2 * yva.mean() / 0.0005) * 0.0005)
        for seed in a.seeds:
            if (ds, seed) in done:
                continue
            t0 = time.time()
            stack = models.CSHStack(seed, hp, ep)
            makers = stack._bases()
            oof = np.zeros((len(y), len(makers)))
            for fa, fb in StratifiedKFold(2, shuffle=True, random_state=seed).split(np.zeros(len(y)), y):
                Xa, (Xb,) = encode(tr.iloc[fa], [tr.iloc[fb]], cat, num, drop)   # fold-wise fit
                for j, mk in enumerate(makers):
                    oof[fb, j] = mk().fit(Xa, y[fa]).predict_proba(Xb)[:, 1]
            stack.bases_ = [mk().fit(Xtr, y) for mk in makers]
            Zva = stack._z(Xva)
            best = None
            for w in stack.weights:
                meta = LogisticRegression(max_iter=1000, class_weight={0: 1, 1: w}).fit(_logit(oof), y)
                v = average_precision_score(yva, meta.predict_proba(Zva)[:, 1])
                if best is None or v > best[0]:
                    best = (v, w, meta)
            stack.val_ap_, stack.w_, stack.meta_ = best
            s_va, s_te = stack.predict_proba(Xva)[:, 1], stack.predict_proba(Xte)[:, 1]
            res = M.evaluate(yte, s_te, yva, s_va, budget)
            row = dict(dataset=ds, seed=seed, cost_weight=stack.w_, sec=round(time.time() - t0, 1), **res)
            pd.DataFrame([row]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            print(f"{ds} seed {seed}  fold-wise CS-HStack PR-AUC {res['pr_auc']:.4f}  w={stack.w_}  "
                  f"({row['sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
