"""Dependence-aware bootstrap for CS-HStack against the rebuilt published pipelines.

For every pipeline in results/compare_v2_runs.csv (documented and tuned versions), the paired
PR-AUC difference CS-HStack minus pipeline is computed on seed-averaged test scores and
bootstrapped three ways (B = 1000 each):
  transaction : stratified resampling of rows (fraud and legitimate rows separately)
  time block  : resampling of contiguous time blocks (CC 10 min, PaySim 1 step, IEEE-CIS and
                Sparkov 1 day); BAF has no within-month timestamp, so not applicable
  account     : resampling of account clusters (Sparkov cc_num; IEEE-CIS card1 as a card proxy)
p = 2 min(k_le + 1, k_ge + 1) / (B + 1). Holm correction within each family, where a family is
one dataset, one version set (documented or tuned) and one bootstrap type.

Needs results/cshstack_test_scores.npz (CS-HStack seed-averaged test scores and test labels)
and the results/preds/cmp2_*.npz files written by run_compare_v2.py.
Output: results/bootstrap_v2.csv (resumes if stopped)
Usage:  python run_bootstrap_v2.py            (all datasets)
        python run_bootstrap_v2.py ieee sparkov
"""
import os
import sys

import numpy as np
import pandas as pd

import config as C
import data
from metrics import _weighted_ap

B = 1000
P = os.path.join(C.OUT_DIR, "preds")
OUT = os.path.join(C.OUT_DIR, "bootstrap_v2.csv")


def meta(ds):
    tr, va, te, feats, ycol, _, _ = data.LOADERS[ds]()
    blocks, clusters = None, None
    if ds == "cc":
        blocks = (te["Time"].to_numpy() // 600).astype(int)
    elif ds == "ieee":
        blocks = (te["TransactionDT"].to_numpy() // 86400).astype(int)
        clusters = pd.factorize(te["card1"])[0]
    elif ds == "paysim":
        blocks = te["step"].to_numpy().astype(int)
    elif ds == "sparkov":
        blocks = (te["unix_time"].to_numpy() // 86400).astype(int)
        clusters = pd.factorize(te["cc_num"])[0]
    return te[ycol].to_numpy().astype(np.float64), blocks, clusters


def boot(y, a, b, kind, groups=None, seed=0):
    rng = np.random.default_rng(seed)
    oa, ob = np.argsort(-a, kind="mergesort"), np.argsort(-b, kind="mergesort")
    ya, yb = y[oa], y[ob]
    one = np.ones(len(y))
    obs = _weighted_ap(ya, one) - _weighted_ap(yb, one)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    ng = None
    if groups is not None:
        g = pd.factorize(groups)[0]
        ng = int(g.max() + 1)
    d = np.empty(B)
    for i in range(B):
        if kind == "transaction":
            w = np.zeros(len(y))
            w[pos] = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)))
            w[neg] = rng.multinomial(len(neg), np.full(len(neg), 1 / len(neg)))
        else:
            w = rng.multinomial(ng, np.full(ng, 1 / ng))[g].astype(float)
        d[i] = _weighted_ap(ya, w[oa]) - _weighted_ap(yb, w[ob])
    p = min(1.0, 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (B + 1))
    return obs, np.quantile(d, 0.025), np.quantile(d, 0.975), p, ng


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    dsets = sys.argv[1:] or ["cc", "ieee", "paysim", "sparkov", "baf"]
    cs = np.load(os.path.join(C.OUT_DIR, "cshstack_test_scores.npz"))
    runs = pd.read_csv(os.path.join(C.OUT_DIR, "compare_v2_runs.csv"))
    done = set()
    if os.path.exists(OUT):
        o = pd.read_csv(OUT)
        done = set(zip(o.dataset, o.pipeline, o.version, o.bootstrap))
    for ds in dsets:
        y, blocks, clusters = meta(ds)
        if not np.array_equal(y.astype(np.int8), cs[f"{ds}_y"]):
            sys.exit(f"{ds}: test labels differ from the CS-HStack file; check the data version.")
        a = cs[f"{ds}_cs"].astype(np.float64)
        pairs = runs[runs.dataset == ds][["pipeline", "version"]].drop_duplicates()
        for pipe, ver in pairs.itertuples(index=False):
            files = [os.path.join(P, f"cmp2_{ds}_{pipe}_{ver}_{s}.npz") for s in C.SEEDS]
            files = [f for f in files if os.path.exists(f)]
            if not files:
                print(f"{ds} {pipe} {ver}: no prediction files, skipped")
                continue
            b = np.mean([np.load(f)["s_te"] for f in files], axis=0).astype(np.float64)
            for kind, grp in (("transaction", None), ("time block", blocks), ("account", clusters)):
                if (kind != "transaction" and grp is None) or (ds, pipe, ver, kind) in done:
                    continue
                obs, lo, hi, p, ng = boot(y, a, b, kind, grp)
                row = dict(dataset=ds, pipeline=pipe, version=ver, n_seeds=len(files), bootstrap=kind,
                           n_groups=ng, diff=obs, ci_low=lo, ci_high=hi, p=p, B=B)
                pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
                print(f"{ds:8s} {pipe:14s} {ver:5s} {kind:11s} diff {obs:+.4f} "
                      f"[{lo:+.4f}, {hi:+.4f}] p={p:.3f}", flush=True)
    o = pd.read_csv(OUT)
    o["family"] = np.where(o.version == "tuned", "tuned", "documented")
    o["p_holm"] = o.groupby(["dataset", "family", "bootstrap"])["p"].transform(holm)
    o["result"] = np.where(o.p_holm >= 0.05, "no significant difference",
                           np.where(o["diff"] > 0, "CS-HStack better", "pipeline better"))
    o.to_csv(OUT.replace(".csv", "_holm.csv"), index=False)
    print("\nSummary (count of results per bootstrap type):")
    print(o.groupby(["family", "bootstrap", "result"]).size().to_string())
    print(f"\nSaved {OUT.replace('.csv', '_holm.csv')}")


if __name__ == "__main__":
    main()
