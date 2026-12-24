"""What does each part of CS-HStack contribute?

One pass per dataset and seed: the four base learners give out-of-fold (OOF) scores on the
training split (2 folds, EC-SMOTE inside each fold), then are refitted on the full training split.
From the same OOF and refitted bases, these variants are scored:
  mean_prob        simple mean of the four base probabilities (no meta-learner)
  mean_logit       simple mean of the four base logits
  stack_w1         logistic meta-learner, unweighted (w = 1)
  stack_full       logistic meta-learner, w chosen from {1, 5, 20} on validation PR-AUC (= CS-HStack)
  stack_no_ec      as stack_full without the EC-SMOTE base learner
  stack_no_hgb / stack_no_et / stack_no_lr   leave one other base learner out
Also recorded: validation and test scores (for cost analysis), Brier score and expected calibration
error (ECE, 10 equal-frequency bins), fit time and scoring latency (ms per 1,000 rows).
Output: results/stack_ablation.csv and results/preds/abl_{ds}_{variant}_{seed}.npz
    python run_stack_ablation.py [--datasets ...] [--seeds ...]
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold

import config as C
import data
import metrics as M
import models
from models import _logit

NAMES = ["hgb", "ec", "et", "lr"]


def ece(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def fit_meta(oof, y, Zva, yva, cols, weights):
    best = None
    for w in weights:
        meta = LogisticRegression(max_iter=1000, class_weight={0: 1, 1: w}).fit(_logit(oof[:, cols]), y)
        v = average_precision_score(yva, meta.predict_proba(Zva[:, cols])[:, 1])
        if best is None or v > best[0]:
            best = (v, w, meta)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cc", "ieee", "paysim", "sparkov", "baf"])
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    a = ap.parse_args()
    tuned = json.load(open(os.path.join(C.OUT_DIR, "o2_tuned.json")))
    out = os.path.join(C.OUT_DIR, "stack_ablation.csv")
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out)
        done = set(zip(d.dataset, d.seed))
    for seed in a.seeds:                       # seed-major: partial runs still cover every dataset
        for ds in a.datasets:
            if (ds, seed) in done:
                continue
            D = data.get(ds)
            X, y, Xva, yva, Xte, yte = D["Xtr"], D["ytr"], D["Xva"], D["yva"], D["Xte"], D["yte"]
            st = models.CSHStack(seed, tuned.get(f"{ds}|hgb|none"), tuned.get(f"{ds}|hgb|ec_smote"))
            makers = st._bases()
            t0 = time.time()
            oof = np.zeros((len(y), 4))
            for fa, fb in StratifiedKFold(2, shuffle=True, random_state=seed).split(X, y):
                for j, mk in enumerate(makers):
                    oof[fb, j] = mk().fit(X[fa], y[fa]).predict_proba(X[fb])[:, 1]
            bases = [mk().fit(X, y) for mk in makers]
            fit_sec = time.time() - t0
            Pva = np.column_stack([m.predict_proba(Xva)[:, 1] for m in bases])
            t1 = time.time()
            Pte = np.column_stack([m.predict_proba(Xte)[:, 1] for m in bases])
            base_ms = (time.time() - t1) / len(yte) * 1000 * 1000
            Zva, Zte = _logit(Pva), _logit(Pte)
            variants = {"mean_prob": (Pva.mean(1), Pte.mean(1), np.nan),
                        "mean_logit": (1 / (1 + np.exp(-Zva.mean(1))), 1 / (1 + np.exp(-Zte.mean(1))), np.nan)}
            specs = {"stack_w1": ([0, 1, 2, 3], (1,)), "stack_full": ([0, 1, 2, 3], (1, 5, 20)),
                     "stack_no_ec": ([0, 2, 3], (1, 5, 20)), "stack_no_hgb": ([1, 2, 3], (1, 5, 20)),
                     "stack_no_et": ([0, 1, 3], (1, 5, 20)), "stack_no_lr": ([0, 1, 2], (1, 5, 20))}
            for name, (cols, ws) in specs.items():
                v, w, meta = fit_meta(oof, y, Zva, yva, cols, ws)
                variants[name] = (meta.predict_proba(Zva[:, cols])[:, 1], meta.predict_proba(Zte[:, cols])[:, 1], w)
            # single-model latency for comparison (HGB base, already fitted)
            t2 = time.time()
            bases[0].predict_proba(Xte)
            hgb_ms = (time.time() - t2) / len(yte) * 1000 * 1000
            rows = []
            for name, (sva, ste, w) in variants.items():
                res = M.evaluate(yte, ste, yva, sva, D["budget"], D["amt_te"])
                rows.append(dict(dataset=ds, seed=seed, variant=name, cost_weight=w, **res,
                                 brier=brier_score_loss(yte, ste), ece=ece(yte, ste),
                                 fit_sec_all=round(fit_sec, 1), score_ms_per_1000_stack=base_ms,
                                 score_ms_per_1000_hgb=hgb_ms))
                np.savez_compressed(os.path.join(C.OUT_DIR, "preds", f"abl_{ds}_{name}_{seed}.npz"),
                                    s_te=ste.astype(np.float32), s_va=sva.astype(np.float32))
            pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            print(f"{ds} seed {seed}: " + " ".join(f"{r['variant']}={r['pr_auc']:.4f}" for r in rows) +
                  f"  ({fit_sec:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
