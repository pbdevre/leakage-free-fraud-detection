"""Comparison with published pipelines rebuilt with their own learners.

Published pipelines are rebuilt with the learners and settings their papers document (real
XGBoost / LightGBM / CatBoost), under the leakage-free protocol (chronological split, training-only
fitting and resampling, natural-prevalence test, validation-chosen threshold).

For every boosting pipeline two versions are run:
  doc   : the paper's documented settings (library defaults where the paper gives none)
  tuned : a validation grid of 6 configurations (learning rate {0.05, 0.1} x max depth {4, 6, 8},
          up to 1,000 trees with early stopping after 50 rounds on validation log-loss), keeping the
          paper's imbalance treatment. The configuration is chosen on seed 0 by validation PR-AUC
          and then fixed for seeds 1-4. CS-HStack's own selection budget was 4 HGB settings,
          4 EC-SMOTE HGB settings and 3 cost weights, so the tuned grid is comparable.
The tuned XGBoost without resampling (wu_plain tuned) also serves as the fully tuned single booster.

Pipelines (paper settings):
  wu_plain / wu_classwt Wu (2026): XGBoost 500 trees, depth 7, lr 0.05, subsample 0.8, colsample 0.8, hist;
                              class weight s = n_neg / n_pos on the training split (classwt only)
  swaqeeb_xgb Swaqeeb (2026)          : XGBoost, no resampling, settings not reported -> library defaults
  iqbal_xgb Iqbal et al. (2025)            : SMOTE 1:1 (training only) + XGBoost lr 0.05, 300 trees, depth 6, spw 10
  almalki_stack Almalki and Masud (2025)        : SMOTE 1:1 (training only) + stacking of XGBoost, LightGBM, CatBoost
                              (300 rounds each), XGBoost meta-learner, 5-fold
  hayat_mlp Hayat and Magnier (2025)             : SMOTE 1:1 + MLP 1 x 32 ReLU, Adam 1e-3, batch 32, 20 epochs
  iqbal_rf Iqbal et al. (2025)             : SMOTE 1:1 + RF 500 trees (CC); 100 trees on the larger datasets (compute)
  albalawi_rf/dt/lr Albalawi and Dardouri (2025)     : SMOTE 1:1 + standardisation + the paper's grids, chosen on validation

Usage:  python run_compare_v2.py [--only wu] [--datasets cc ieee ...] [--seeds 0 1 2 3 4]
Output: results/compare_v2_runs.csv, results/preds/cmp2_<ds>_<pipeline>_<version>_<seed>.npz
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config as C
import data
import metrics as M
from resample import smote

import xgboost as xgb
import lightgbm as lgb
import catboost as cb

GRID = [dict(learning_rate=lr, max_depth=d) for lr in (0.05, 0.1) for d in (4, 6, 8)]


def xgb_model(seed, params, spw=1.0, es=False):
    p = dict(tree_method="hist", n_jobs=-1, random_state=seed, eval_metric="logloss", scale_pos_weight=spw)
    p.update(params)
    if es:
        p.update(n_estimators=1000, early_stopping_rounds=50)
    return xgb.XGBClassifier(**p)


WU = dict(n_estimators=500, max_depth=7, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)
IQ = dict(n_estimators=300, max_depth=6, learning_rate=0.05)

# name -> (resampling, kind, documented params or factory, scale_pos_weight rule)
BOOST = {
    "wu_plain": ("none", WU, lambda y: 1.0),
    "wu_classwt": ("none", WU, lambda y: (y == 0).sum() / (y == 1).sum()),
    "swaqeeb_xgb": ("none", {}, lambda y: 1.0),
    "iqbal_xgb": ("smote1", IQ, lambda y: 10.0),
}


def almalki(seed):
    base = [("xgb", xgb.XGBClassifier(n_estimators=300, tree_method="hist", n_jobs=-1, random_state=seed,
                                      eval_metric="logloss")),
            ("lgb", lgb.LGBMClassifier(n_estimators=300, random_state=seed, verbose=-1)),
            ("cb", cb.CatBoostClassifier(iterations=300, random_seed=seed, verbose=0, thread_count=-1))]
    meta = xgb.XGBClassifier(n_estimators=100, max_depth=3, random_state=seed, eval_metric="logloss")
    return StackingClassifier(base, final_estimator=meta, cv=5, n_jobs=1)


OTHER = {
    "almalki_stack": ("smote1", lambda s, ds: almalki(s), None),
    "hayat_mlp": ("smote1", lambda s, ds: make_pipeline(StandardScaler(), MLPClassifier(
        (32,), learning_rate_init=1e-3, batch_size=32, max_iter=20, random_state=s)), None),
    "iqbal_rf": ("smote1", lambda s, ds: RandomForestClassifier(500 if ds == "cc" else 100, n_jobs=-1,
                                                                random_state=s), None),
    "albalawi_rf": ("smote1", None, [dict(n_estimators=n, max_depth=d) for n in (100, 200) for d in (10, None)]),
    "albalawi_dt": ("smote1", None, [dict(max_depth=d, min_samples_leaf=l) for d in (5, 10, 20, None) for l in (1, 2, 4)]),
    "albalawi_lr": ("smote1", None, [dict(C=c) for c in (0.01, 0.1, 1, 10)]),
}


def albalawi_model(name, seed, p):
    if name == "albalawi_rf":
        return make_pipeline(StandardScaler(), RandomForestClassifier(n_jobs=-1, random_state=seed, **p))
    if name == "albalawi_dt":
        return make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=seed, **p))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, solver="liblinear", **p))


def resample(kind, X, y, seed):
    if kind == "smote1":
        Xr, yr, _ = smote(X, y, seed, ratio=1.0)
        return Xr, yr
    return X, y


def log_row(out, ds, pipe, ver, seed, params, D, s_va, s_te, sec):
    res = M.evaluate(D["yte"], s_te, D["yva"], s_va, D["budget"], D["amt_te"])
    row = dict(dataset=ds, pipeline=pipe, version=ver, seed=seed, params=json.dumps(params, default=str),
               sec=round(sec, 1), **res)
    pd.DataFrame([row]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
    np.savez_compressed(os.path.join(C.OUT_DIR, "preds", f"cmp2_{ds}_{pipe}_{ver}_{seed}.npz"),
                        s_te=s_te.astype(np.float32), s_va=s_va.astype(np.float32))
    print(f"  {pipe:14s} {ver:5s} seed {seed}  PR-AUC {res['pr_auc']:.4f}  ({sec:.0f}s)  {params}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cc", "ieee", "paysim", "sparkov", "baf"])
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    out = os.path.join(C.OUT_DIR, "compare_v2_runs.csv")
    os.makedirs(os.path.join(C.OUT_DIR, "preds"), exist_ok=True)
    done, chosen = set(), {}
    if os.path.exists(out):
        d = pd.read_csv(out)
        done = set(zip(d.dataset, d.pipeline, d.version, d.seed))
        for r in d[(d.version.isin(["tuned", "grid"])) & (d.seed == 0)].itertuples():
            chosen[(r.dataset, r.pipeline)] = json.loads(r.params)
    order = list(BOOST) + list(OTHER)
    for ds in a.datasets:
        D = data.get(ds)
        print(f"[{ds}]", flush=True)
        for pipe in order:
            if a.only and a.only not in pipe:
                continue
            for seed in a.seeds:
                Xa, ya = None, None
                if pipe in BOOST:
                    rs, doc, spw_rule = BOOST[pipe]
                    if (ds, pipe, "doc", seed) not in done:
                        t0 = time.time()
                        Xa, ya = resample(rs, D["Xtr"], D["ytr"], seed)
                        m = xgb_model(seed, doc, spw_rule(D["ytr"])).fit(Xa, ya)
                        log_row(out, ds, pipe, "doc", seed, doc, D, m.predict_proba(D["Xva"])[:, 1],
                                m.predict_proba(D["Xte"])[:, 1], time.time() - t0)
                    if (ds, pipe, "tuned", seed) not in done:
                        t0 = time.time()
                        if Xa is None:
                            Xa, ya = resample(rs, D["Xtr"], D["ytr"], seed)
                        spw = spw_rule(D["ytr"])
                        if (ds, pipe) not in chosen:          # select on seed 0 (or first seed run)
                            best = None
                            for g in GRID:
                                m = xgb_model(seed, g, spw, es=True).fit(Xa, ya, eval_set=[(D["Xva"], D["yva"])],
                                                                         verbose=False)
                                v = average_precision_score(D["yva"], m.predict_proba(D["Xva"])[:, 1])
                                if best is None or v > best[0]:
                                    best = (v, dict(g, n_estimators=int(m.best_iteration) + 1), m)
                            chosen[(ds, pipe)] = best[1]
                            m = best[2]
                        else:
                            m = xgb_model(seed, chosen[(ds, pipe)], spw).fit(Xa, ya)
                        log_row(out, ds, pipe, "tuned", seed, chosen[(ds, pipe)], D,
                                m.predict_proba(D["Xva"])[:, 1], m.predict_proba(D["Xte"])[:, 1], time.time() - t0)
                else:
                    rs, factory, grid = OTHER[pipe]
                    ver = "grid" if grid else "doc"
                    if (ds, pipe, ver, seed) in done:
                        continue
                    t0 = time.time()
                    Xa, ya = resample(rs, D["Xtr"], D["ytr"], seed)
                    if grid:
                        if (ds, pipe) not in chosen:
                            best = None
                            for g in grid:
                                m = albalawi_model(pipe, seed, g).fit(Xa, ya)
                                v = average_precision_score(D["yva"], m.predict_proba(D["Xva"])[:, 1])
                                if best is None or v > best[0]:
                                    best = (v, g, m)
                            chosen[(ds, pipe)], m = best[1], best[2]
                        else:
                            m = albalawi_model(pipe, seed, chosen[(ds, pipe)]).fit(Xa, ya)
                        params = chosen[(ds, pipe)]
                    else:
                        m = factory(seed, ds).fit(Xa, ya)
                        params = {}
                    log_row(out, ds, pipe, ver, seed, params, D, m.predict_proba(D["Xva"])[:, 1],
                            m.predict_proba(D["Xte"])[:, 1], time.time() - t0)


if __name__ == "__main__":
    main()
