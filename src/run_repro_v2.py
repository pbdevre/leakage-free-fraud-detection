"""Reproduction study: published pipelines under a ladder of matched controls.

Each published pipeline is rebuilt with the settings its paper documents, then run under a
ladder of matched controls so that each protocol effect is measured on its own.

  L0  contaminated control : scaler + SMOTE (1:1) on ALL rows, then random stratified 80/20 split.
                             Synthetic frauds land in the test set (test ~50% fraud).
  L1  pre-split SMOTE      : random stratified 80/20 split of REAL rows first (fixed by seed);
                             scaler + SMOTE fitted on all real rows; training = real train rows +
                             all synthetic rows; test = the real test rows only (natural prevalence).
  L2  train-only SMOTE     : same real split and same real test rows as L1; scaler + SMOTE fitted on
                             the real training rows only.
  L2b balanced real test   : the L2 model scored on a balanced subsample of the same real test rows
                             (all test frauds + an equal number of test legitimate rows).
  L3  chronological        : the frozen protocol (time split, train-only fitting, natural prevalence).

Matched effects (paired by seed):
  pre-split resampling = L1 - L2   (same evaluated real rows)
  balanced test        = L2b - L2  (same model)
  time split           = L2 - L3   (both natural prevalence)
  synthetic test rows  = L0 - L1

For L1 and L2, 20% of the real training rows are held out as validation, so a validation-chosen
F1 threshold can be reported next to the fixed 0.5. L3 uses the protocol's own validation split.

Usage:  python run_repro_v2.py --seeds 0 1 2 3 4 [--only Albalawi]
Results are appended to results/repro_v2_runs.csv (resumable).
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config as C
import data
from resample import smote

try:
    import xgboost as xgb
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False
try:
    import lightgbm as lgb
    HAVE_LGB = True
except ImportError:
    HAVE_LGB = False
try:
    import catboost as cb
    HAVE_CB = True
except ImportError:
    HAVE_CB = False


# ------------------------------------------------------------ documented models
def iqbal_xgb(s):
    # Iqbal et al. (2025) Sec. 3.3.2: learning_rate 0.05, n_estimators 300, max_depth 6, scale_pos_weight 10
    if HAVE_XGB:
        return xgb.XGBClassifier(learning_rate=0.05, n_estimators=300, max_depth=6,
                                 scale_pos_weight=10, tree_method="hist", n_jobs=-1,
                                 random_state=s, eval_metric="logloss")
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_depth=6,
                                          class_weight={0: 1, 1: 10}, early_stopping=False,
                                          random_state=s)


def almalki_stack(s):
    # Almalki and Masud (2025) Sec. 3.6: XGBoost + LightGBM + CatBoost, XGBoost meta-learner, 5-fold CV.
    base = []
    if HAVE_XGB:
        base.append(("xgb", xgb.XGBClassifier(n_estimators=300, tree_method="hist", n_jobs=-1,
                                              random_state=s, eval_metric="logloss")))
    if HAVE_LGB:
        base.append(("lgb", lgb.LGBMClassifier(n_estimators=300, random_state=s, verbose=-1)))
    if HAVE_CB:
        base.append(("cb", cb.CatBoostClassifier(iterations=300, random_seed=s, verbose=0)))
    while len(base) < 3:   # stand-ins when a library is missing
        lr = (0.05, 0.1, 0.2)[len(base)]
        base.append((f"hgb{len(base)}", HistGradientBoostingClassifier(
            learning_rate=lr, max_iter=300, random_state=s)))
    meta = (xgb.XGBClassifier(n_estimators=100, max_depth=3, random_state=s, eval_metric="logloss")
            if HAVE_XGB else HistGradientBoostingClassifier(max_iter=100, max_depth=3, random_state=s))
    return StackingClassifier(base, final_estimator=meta, cv=5, n_jobs=1)


# name: (dataset, model factory, needs scaling, documented reading, settings note)
PIPELINES = {
    "Hayat & Magnier 2025: SMOTE + MLP Hayat and Magnier (2025)": (
        "cc", lambda s: MLPClassifier((32,), activation="relu", solver="adam",
                                      learning_rate_init=1e-3, batch_size=32, max_iter=20,
                                      random_state=s),
        True, "L0 (deliberately flawed by the authors) and L2 (their corrected pipeline)",
        "1 hidden layer of 32 ReLU units, Adam lr 1e-3, batch 32, 20 epochs"),
    "Iqbal et al. 2025: SMOTE + RF Iqbal et al. (2025)": (
        "cc", lambda s: RandomForestClassifier(500, max_depth=None, bootstrap=True, n_jobs=-1,
                                               random_state=s),
        False, "L2 (Sec. 3.2.1, 4.1) or L1 (Sec. 3.6.5); contradictory",
        "500 trees, max_depth None, class_weight None, no scaling"),
    "Iqbal et al. 2025: SMOTE + XGBoost Iqbal et al. (2025)": (
        "cc", iqbal_xgb, False, "L2 (Sec. 3.2.1, 4.1) or L1 (Sec. 3.6.5); contradictory",
        "lr 0.05, 300 trees, max_depth 6, scale_pos_weight 10"),
    "Albalawi and Dardouri 2025: SMOTE + RF Albalawi and Dardouri (2025)": (
        "cc", lambda s: RandomForestClassifier(100, max_depth=None, min_samples_split=2,
                                               min_samples_leaf=1, n_jobs=-1, random_state=s),
        True, "L2 (SMOTE on training data, held-out test)",
        "grid only reported; grid point equal to scikit-learn defaults (100 trees)"),
    "Albalawi and Dardouri 2025: SMOTE + DT Albalawi and Dardouri (2025)": (
        "cc", lambda s: DecisionTreeClassifier(max_depth=None, min_samples_split=2,
                                               min_samples_leaf=1, random_state=s),
        True, "L2 (SMOTE on training data, held-out test)",
        "grid only reported; grid point equal to scikit-learn defaults"),
    "Albalawi and Dardouri 2025: SMOTE + LR Albalawi and Dardouri (2025)": (
        "cc", lambda s: LogisticRegression(C=1.0, penalty="l2", solver="liblinear", max_iter=2000),
        True, "L2 (SMOTE on training data, held-out test)",
        "C = 1, L2 penalty, liblinear (grid point equal to defaults)"),
    "Almalki and Masud 2025: SMOTE + stacked boosting Almalki and Masud (2025)": (
        "ieee", almalki_stack, False,
        "L2 with validation threshold (Sec. 3.7-3.8); reported test counts are ~50% fraud, as in L0",
        "XGBoost + LightGBM + CatBoost, XGBoost meta-learner, 5-fold stacking"),
}


# ------------------------------------------------------------ helpers
def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    i = int(np.nanargmax(f1[:-1])) if len(th) else 0
    return float(th[i]) if len(th) else 0.5


def score(y, p, thr):
    yh = (p >= thr).astype(int)
    return dict(accuracy=accuracy_score(y, yh), precision=precision_score(y, yh, zero_division=0),
                recall=recall_score(y, yh, zero_division=0), f1=f1_score(y, yh, zero_division=0))


def fit_predict(make, seed, scale, Xa, ya, Xv, Xb_list):
    if scale:
        sc = StandardScaler().fit(Xa)
        Xa = sc.transform(Xa)
        Xv = sc.transform(Xv) if Xv is not None else None
        Xb_list = [sc.transform(X) for X in Xb_list]
    m = make(seed).fit(Xa, ya)
    pv = m.predict_proba(Xv)[:, 1] if Xv is not None else None
    return pv, [m.predict_proba(X)[:, 1] for X in Xb_list]


def rows_for(name, ds, level, seed, yb, pb, pv, yv, sec, extra=None):
    out = []
    thr_v = best_f1_threshold(yv, pv) if pv is not None else np.nan
    for tname, thr in (("0.5", 0.5), ("validation", thr_v)):
        if np.isnan(thr):
            continue
        r = score(yb, pb, thr)
        out.append(dict(pipeline=name, dataset=ds, level=level, seed=seed, threshold=tname,
                        thr_value=round(float(thr), 4), **r,
                        roc_auc=roc_auc_score(yb, pb), pr_auc=average_precision_score(yb, pb),
                        test_fraud_share=float(yb.mean()), n_test=len(yb), n_test_fraud=int(yb.sum()),
                        sec=sec, xgboost_real=HAVE_XGB, **(extra or {})))
    return out


def run_one(name, ds, make, scale, cache, seed):
    Xf, yf, D = cache[ds]
    res = []
    idx = np.arange(len(yf))

    # ---- L0 contaminated control: SMOTE on everything, split afterwards
    t0 = time.time()
    Xs, ys, _ = smote(Xf, yf, seed, ratio=1.0)
    Xa, Xb, ya, yb = train_test_split(Xs, ys, test_size=0.2, stratify=ys, random_state=seed)
    Xa, Xv, ya, yv = train_test_split(Xa, ya, test_size=0.2, stratify=ya, random_state=seed)
    pv, (pb,) = fit_predict(make, seed, scale, Xa, ya, Xv, [Xb])
    res += rows_for(name, ds, "L0", seed, yb, pb, pv, yv, round(time.time() - t0, 1))

    # ---- common real split for L1 / L2 / L2b
    i_tr, i_te = train_test_split(idx, test_size=0.2, stratify=yf, random_state=seed)
    i_fit, i_val = train_test_split(i_tr, test_size=0.2, stratify=yf[i_tr], random_state=seed)
    Xte, yte = Xf[i_te], yf[i_te]
    rng = np.random.default_rng(1000 + seed)
    leg = np.flatnonzero(yte == 0)
    bal = np.sort(np.concatenate([np.flatnonzero(yte == 1),
                                  rng.choice(leg, int(yte.sum()), replace=False)]))

    # ---- L1 pre-split SMOTE: synthetic rows built from ALL real frauds (test frauds included)
    t0 = time.time()
    Xs, ys, info = smote(Xf, yf, seed, ratio=1.0)
    syn = Xs[len(yf):]
    Xa = np.vstack([Xf[i_fit], syn])
    ya = np.concatenate([yf[i_fit], np.ones(len(syn), np.int8)])
    pv, (pb,) = fit_predict(make, seed, scale, Xa, ya, Xf[i_val], [Xte])
    res += rows_for(name, ds, "L1", seed, yte, pb, pv, yf[i_val], round(time.time() - t0, 1))

    # ---- L2 train-only SMOTE (and L2b on the balanced real test)
    t0 = time.time()
    Xa, ya, _ = smote(Xf[i_fit], yf[i_fit], seed, ratio=1.0)
    pv, (pb,) = fit_predict(make, seed, scale, Xa, ya, Xf[i_val], [Xte])
    sec = round(time.time() - t0, 1)
    res += rows_for(name, ds, "L2", seed, yte, pb, pv, yf[i_val], sec)
    res += rows_for(name, ds, "L2b", seed, yte[bal], pb[bal], pv, yf[i_val], sec)

    # ---- L3 chronological frozen protocol
    t0 = time.time()
    Xa, ya, _ = smote(D["Xtr"], D["ytr"], seed, ratio=1.0)
    pv, (pb,) = fit_predict(make, seed, scale, Xa, ya, D["Xva"], [D["Xte"]])
    res += rows_for(name, ds, "L3", seed, D["yte"], pb, pv, D["yva"], round(time.time() - t0, 1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    ap.add_argument("--only", default=None, help="run pipelines whose name contains this text")
    a = ap.parse_args()
    out = os.path.join(C.OUT_DIR, "repro_v2_runs.csv")
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out)
        done = set(zip(d["pipeline"], d["seed"]))
    print(f"xgboost={HAVE_XGB} lightgbm={HAVE_LGB} catboost={HAVE_CB}", flush=True)
    cache = {}
    for name, (ds, make, scale, reading, note) in PIPELINES.items():
        if a.only and a.only.lower() not in name.lower():
            continue
        if ds not in cache:
            tr, va, te, feats, ycol, _, _ = data.LOADERS[ds]()
            full = pd.concat([tr, va, te])
            cache[ds] = (full[feats].to_numpy(np.float32), full[ycol].to_numpy().astype(np.int8),
                         data.get(ds))
        for seed in a.seeds:
            if (name, seed) in done:
                continue
            t0 = time.time()
            res = run_one(name, ds, make, scale, cache, seed)
            pd.DataFrame(res).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            f1s = {r["level"]: r["f1"] for r in res if r["threshold"] == "0.5"}
            print(f"{name[:48]:48s} seed {seed}  F1@0.5 " +
                  " ".join(f"{k}={v:.3f}" for k, v in f1s.items()) +
                  f"  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
