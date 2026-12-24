"""Isolate the EC-SMOTE filters and compare with matched controls.

For each dataset and seed, one pool of SMOTE candidates (3x the number needed) is built and every
filter mask is computed on the whole pool, so all variants draw from the same candidates:
  F1 only, F2 only, F3 only, F1+F2 (no attribution filter), F1+F2+F3 (= EC-SMOTE),
  random rejection : survivors drawn at random from the pool, same number as EC-SMOTE keeps
                     (count-matched ordinary SMOTE),
  global F3        : F1+F2, then the attribution filter compares each candidate with the MEAN
                     attribution of ALL real frauds (a global, importance-preserving acceptance
                     rule of the K-IPO type) instead of its 5 nearest real frauds; the threshold is
                     the median similarity of real frauds to that global mean.
Each variant samples the same final number of synthetic frauds (1:10) and trains tuned HGB.
Also recorded per dataset and seed:
  explanation preservation: on up to 300 held-out real test frauds, cosine similarity and top-5
    overlap between the occlusion attributions of each trained detector and those of the detector
    trained without resampling (higher = the detector's explanations of real frauds changed less);
  local compactness of the training frauds: share of frauds among each fraud's 5 nearest training
    rows, and the ratio of mean fraud-to-fraud to fraud-to-legitimate nearest-neighbour distance.
Output: results/ec_ablation.csv, results/ec_compactness.csv
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

import config as C
import data
import metrics as M
import models
from resample import _n_needed, _occlusion_attr, _scaler, smote


def unit(A):
    n = np.linalg.norm(A, axis=1, keepdims=True)
    return A / np.where(n == 0, 1, n)


def masks(X, y, seed, factor=3):
    sc = _scaler(X)
    n_need = _n_needed(y, C.SAMPLING_RATIO)
    Xc, _, _ = smote(X, y, seed + 1000, n_new=n_need * factor)
    cand = Xc[len(X):]
    mino = np.flatnonzero(y == 1)
    base = np.median(X, axis=0)
    nn = NearestNeighbors(n_neighbors=5).fit(sc(X))
    F1 = (y[nn.kneighbors(sc(cand), return_distance=False)] == 1).sum(1) >= 2
    oof = np.zeros(len(y), np.float32)
    fold_of = np.zeros(len(y), int)
    pil = []
    for f, (a, b) in enumerate(StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y)):
        m = HistGradientBoostingClassifier(max_iter=150, class_weight="balanced", random_state=seed).fit(X[a], y[a])
        oof[b] = m.predict_proba(X[b])[:, 1]
        fold_of[b] = f
        pil.append(m)
    F2 = np.mean([m.predict_proba(cand)[:, 1] for m in pil], axis=0) >= np.quantile(oof[mino], 0.20)
    A_real = np.zeros((len(mino), X.shape[1]), np.float32)
    for f, m in enumerate(pil):
        sel = fold_of[mino] == f
        if sel.any():
            A_real[sel], _ = _occlusion_attr(m, X[mino[sel]], base)
    A_c = np.mean([_occlusion_attr(m, cand, base)[0] for m in pil], axis=0)
    Xr = sc(X[mino])
    nnr = NearestNeighbors(n_neighbors=6).fit(Xr)
    idx_r = nnr.kneighbors(Xr, return_distance=False)[:, 1:]
    tau = np.median((unit(A_real) * unit(A_real[idx_r].mean(1))).sum(1))
    idx_c = nnr.kneighbors(sc(cand), n_neighbors=5, return_distance=False)
    F3 = (unit(A_c) * unit(A_real[idx_c].mean(1))).sum(1) >= tau
    g = unit(A_real.mean(0, keepdims=True))
    tau_g = np.median((unit(A_real) * g).sum(1))
    F3g = (unit(A_c) * g).sum(1) >= tau_g
    return cand, n_need, dict(F1=F1, F2=F2, F3=F3, F3g=F3g), float(tau), float(tau_g)


def compactness(X, y, n_max=20000, seed=0):
    rng = np.random.default_rng(seed)
    sc = _scaler(X)
    Xs = sc(X)
    mino = np.flatnonzero(y == 1)
    leg = np.flatnonzero(y == 0)
    leg_s = rng.choice(leg, min(len(leg), n_max * 5), replace=False)
    pool = np.concatenate([mino, leg_s])
    nn = NearestNeighbors(n_neighbors=6).fit(Xs[pool])
    q = mino if len(mino) <= n_max else rng.choice(mino, n_max, replace=False)
    idx = nn.kneighbors(Xs[q], return_distance=False)[:, 1:]
    share = (y[pool][idx] == 1).mean()
    d_ff = NearestNeighbors(n_neighbors=2).fit(Xs[mino]).kneighbors(Xs[q])[0][:, 1].mean()
    d_fl = NearestNeighbors(n_neighbors=1).fit(Xs[leg_s]).kneighbors(Xs[q])[0][:, 0].mean()
    return float(share), float(d_ff / d_fl)


def attributions(model, X, base):
    A, _ = _occlusion_attr(model, X, base)
    return A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cc", "ieee", "paysim", "sparkov", "baf"])
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    a = ap.parse_args()
    tuned = json.load(open(os.path.join(C.OUT_DIR, "o2_tuned.json")))
    out = os.path.join(C.OUT_DIR, "ec_ablation.csv")
    cout = os.path.join(C.OUT_DIR, "ec_compactness.csv")
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out)
        done = set(zip(d.dataset, d.seed))
    for seed in a.seeds:
        for ds in a.datasets:
            if (ds, seed) in done:
                continue
            t0 = time.time()
            D = data.get(ds)
            X, y = D["Xtr"], D["ytr"]
            if seed == a.seeds[0] and not (os.path.exists(cout) and ds in set(pd.read_csv(cout).dataset)):
                share, ratio = compactness(X, y)
                pd.DataFrame([dict(dataset=ds, fraud_share_5nn=share, nn_dist_ratio_ff_fl=ratio)]).to_csv(
                    cout, mode="a", header=not os.path.exists(cout), index=False)
            cand, n_need, mk, tau, tau_g = masks(X, y, seed)
            rng = np.random.default_rng(seed)
            ec_keep = mk["F1"] & mk["F2"] & mk["F3"]
            variants = {"F1 only": mk["F1"], "F2 only": mk["F2"], "F3 only": mk["F3"],
                        "F1+F2": mk["F1"] & mk["F2"], "EC-SMOTE (F1+F2+F3)": ec_keep,
                        "global F3 (F1+F2+F3g)": mk["F1"] & mk["F2"] & mk["F3g"]}
            rr = np.zeros(len(cand), bool)
            rr[rng.choice(len(cand), int(ec_keep.sum()), replace=False)] = True
            variants["random rejection (count-matched)"] = rr
            hp_ec = tuned.get(f"{ds}|hgb|ec_smote")
            hp_none = tuned.get(f"{ds}|hgb|none")
            # reference detector without resampling, and its attributions on held-out real frauds
            te_f = np.flatnonzero(D["yte"] == 1)
            te_f = te_f if len(te_f) <= 300 else np.random.default_rng(0).choice(te_f, 300, replace=False)
            base = np.median(X, axis=0)
            ref = models.hgb(seed, hp_none).fit(X, y)
            A_ref = attributions(ref, D["Xte"][te_f], base)
            top_ref = np.argsort(-np.abs(A_ref), axis=1)[:, :5]
            rows = []
            for name, keep in variants.items():
                surv = np.flatnonzero(keep)
                take = rng.choice(surv, min(n_need, len(surv)), replace=False) if len(surv) else np.array([], int)
                Xa = np.vstack([X, cand[take]])
                ya = np.concatenate([y, np.ones(len(take), np.int8)])
                m = models.hgb(seed, hp_ec).fit(Xa, ya)
                s_va, s_te = m.predict_proba(D["Xva"])[:, 1], m.predict_proba(D["Xte"])[:, 1]
                res = M.evaluate(D["yte"], s_te, D["yva"], s_va, D["budget"], D["amt_te"])
                A = attributions(m, D["Xte"][te_f], base)
                cos = float((unit(A) * unit(A_ref)).sum(1).mean())
                top = np.argsort(-np.abs(A), axis=1)[:, :5]
                jac = float(np.mean([len(set(t) & set(r)) / len(set(t) | set(r)) for t, r in zip(top, top_ref)]))
                rows.append(dict(dataset=ds, seed=seed, variant=name, pass_rate=float(keep.mean()),
                                 survivors=int(len(surv)), synthetic=int(len(take)), tau=tau, tau_global=tau_g,
                                 expl_cos_vs_none=cos, expl_top5_jaccard_vs_none=jac, **res))
                np.savez_compressed(os.path.join(C.OUT_DIR, "preds", f"ecabl_{ds}_{name.split(' ')[0]}_{seed}.npz"),
                                    s_te=s_te.astype(np.float32), s_va=s_va.astype(np.float32))
            pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            print(f"{ds} seed {seed}: " + " | ".join(f"{r['variant'][:14]} {r['pr_auc']:.4f}" for r in rows) +
                  f"  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
