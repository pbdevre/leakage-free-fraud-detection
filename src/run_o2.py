"""Objective 2: imbalance handling on five datasets (Paper A).

Usage (cloud or laptop):
    python run_o2.py                          # everything (resumes where it stopped)
    python run_o2.py --datasets cc ieee       # some datasets
    python run_o2.py --model et --seeds 0 1 2 # Extra Trees robustness check
Results go to results/o2_runs.csv, results/o2_importance.csv and results/preds/*.npz.
Each finished run is written immediately, so the script can be stopped and restarted.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.inspection import permutation_importance

import config as C
import data
import metrics as M
from resample import METHODS

HGB_GRID = [dict(learning_rate=lr, max_leaf_nodes=ml) for lr in (0.05, 0.1) for ml in (15, 63)]


def make_model(kind, method, seed, params=None):
    cw = "balanced" if method == "class_weights" else None
    if kind == "hgb":
        p = dict(max_iter=400, early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
                 l2_regularization=1.0, random_state=seed, class_weight=cw)
        p.update(params or {})
        return HistGradientBoostingClassifier(**p)
    return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, max_features="sqrt",
                                n_jobs=-1, random_state=seed, class_weight=cw)


def importance(model, X, y, feats, seed, n_max=20000):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    pos = pos if len(pos) <= n_max // 4 else rng.choice(pos, n_max // 4, replace=False)
    neg = rng.choice(neg, min(len(neg), n_max - len(pos)), replace=False)
    idx = np.concatenate([pos, neg])
    r = permutation_importance(model, X[idx], y[idx], scoring="average_precision",
                               n_repeats=3, random_state=seed, n_jobs=1)
    return dict(zip(feats, r.importances_mean.astype(float)))


def done_keys(path):
    if not os.path.exists(path):
        return set()
    d = pd.read_csv(path)
    return set(zip(d.dataset, d.model, d.method, d.seed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=C.DATASETS)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--model", default="hgb", choices=["hgb", "et"])
    ap.add_argument("--max-minutes", type=float, default=1e9, help="stop starting new runs after this")
    a = ap.parse_args()
    os.makedirs(os.path.join(C.OUT_DIR, "preds"), exist_ok=True)
    runs_csv = os.path.join(C.OUT_DIR, "o2_runs.csv")
    imp_csv = os.path.join(C.OUT_DIR, "o2_importance.csv")
    tuned_json = os.path.join(C.OUT_DIR, "o2_tuned.json")
    tuned = json.load(open(tuned_json)) if os.path.exists(tuned_json) else {}
    t_start = time.time()

    for ds in a.datasets:
        todo = [(m, s) for m in a.methods for s in a.seeds if (ds, a.model, m, s) not in done_keys(runs_csv)]
        if not todo:
            continue
        D = data.get(ds)
        print(f"[{ds}] train {len(D['ytr']):,}  test {len(D['yte']):,}  budget {D['budget']:.4f}", flush=True)
        for method, seed in todo:
            if (time.time() - t_start) / 60 > a.max_minutes:
                print("time limit reached; rerun to continue", flush=True)
                return
            t0 = time.time()
            Xr, yr, info = METHODS[method](D["Xtr"], D["ytr"], seed)
            t_res = time.time() - t0
            key = f"{ds}|{a.model}|{method}"
            if a.model == "hgb" and key not in tuned:
                best = None
                for p in HGB_GRID:              # tuned once per dataset x method on seed 0, by validation PR-AUC
                    m = make_model("hgb", method, 0, p).fit(Xr, yr)
                    v = M.average_precision_score(D["yva"], m.predict_proba(D["Xva"])[:, 1])
                    if best is None or v > best[0]:
                        best = (v, p)
                tuned[key] = best[1]
                json.dump(tuned, open(tuned_json, "w"), indent=1)
            params = tuned.get(key)
            model = make_model(a.model, method, seed, params).fit(Xr, yr)
            s_va = model.predict_proba(D["Xva"])[:, 1]
            s_te = model.predict_proba(D["Xte"])[:, 1]
            res = M.evaluate(D["yte"], s_te, D["yva"], s_va, D["budget"], D["amt_te"])
            imp = importance(model, D["Xva"], D["yva"], D["feats"], seed)
            row = dict(dataset=ds, model=a.model, method=method, seed=seed, n_train=len(yr),
                       n_train_fraud=int(yr.sum()), budget=D["budget"], params=json.dumps(params),
                       resample_sec=round(t_res, 1), total_sec=round(time.time() - t0, 1),
                       info=json.dumps(info, default=lambda o: o.item() if hasattr(o, "item") else str(o)), **res)
            pd.DataFrame([row]).to_csv(runs_csv, mode="a", header=not os.path.exists(runs_csv), index=False)
            pd.DataFrame([dict(dataset=ds, model=a.model, method=method, seed=seed, feature=f, importance=v)
                          for f, v in imp.items()]).to_csv(
                imp_csv, mode="a", header=not os.path.exists(imp_csv), index=False)
            np.savez_compressed(os.path.join(C.OUT_DIR, "preds", f"{ds}_{a.model}_{method}_{seed}.npz"),
                                s_te=s_te.astype(np.float32), s_va=s_va.astype(np.float32))
            print(f"  {method:13s} seed {seed}  PR-AUC {res['pr_auc']:.3f}  R@b {res['recall_at_budget']:.3f}  "
                  f"MCC {res['mcc']:.3f}  ({row['total_sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
