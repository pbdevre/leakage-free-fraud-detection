"""Main result tables (Tables 4, 6, 7) from the saved runs and predictions.

Writes results/revA_table4.csv, revA_table6.csv, revA_h2h.csv and prints a summary.
Two PR-AUC statistics are reported side by side:
  mean per-seed AP   : AP computed for each seed's test scores, then averaged over seeds
  AP of mean scores  : test scores averaged over seeds first, then one AP (used by the bootstrap)
Ranks use mean per-seed AP, unrounded; ties receive average ranks (scipy rankdata), and the
Friedman test (scipy.stats.friedmanchisquare) also uses average ranks within each dataset.
Bootstrap p-values are reported with the +1 correction, p = 2 min(k_le + 1, k_ge + 1) / (B + 1),
where k_le / k_ge are the resamples with difference <= 0 / >= 0; with B = 1000 the smallest
attainable p-value is 0.002.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata
from sklearn.metrics import average_precision_score

import config as C
import data

P = os.path.join(C.OUT_DIR, "preds")
DS = ["cc", "ieee", "paysim", "sparkov", "baf"]


def corrected_p(p_old, B=1000):
    """Convert p = 2 min(frac_le, frac_ge) to the +1-corrected version."""
    k = np.round(np.asarray(p_old, float) * B / 2)
    return np.minimum(1.0, 2 * (k + 1) / (B + 1))


def ap_stats(files, y):
    S = [np.load(f)["s_te"] for f in files if os.path.exists(f)]
    per_seed = [average_precision_score(y, s) for s in S]
    return (np.mean(per_seed), np.std(per_seed, ddof=1) if len(S) > 1 else np.nan,
            average_precision_score(y, np.mean(S, axis=0)), len(S))


def table(prefix_fn, methods, label):
    rows = []
    for ds in DS:
        y = data.get(ds)["yte"]
        for m in methods:
            files = [os.path.join(P, prefix_fn(ds, m, s)) for s in C.SEEDS]
            if not any(os.path.exists(f) for f in files):
                continue
            mean, sd, apm, n = ap_stats(files, y)
            rows.append(dict(dataset=ds, method=m, n_seeds=n, ap_mean_per_seed=mean, ap_sd=sd,
                             ap_of_mean_scores=apm))
    T = pd.DataFrame(rows)
    piv = T.pivot(index="method", columns="dataset", values="ap_mean_per_seed")[DS]
    ranks = piv.apply(lambda c: pd.Series(rankdata(-c.values), index=c.index))
    T["rank"] = [ranks.loc[r.method, r.dataset] for r in T.itertuples()]
    stat, p = friedmanchisquare(*[piv.loc[m].values for m in piv.index])
    piv2 = T.pivot(index="method", columns="dataset", values="ap_of_mean_scores")[DS]
    stat2, p2 = friedmanchisquare(*[piv2.loc[m].values for m in piv2.index])
    T.to_csv(os.path.join(C.OUT_DIR, f"revA_{label}.csv"), index=False)
    print(f"\n=== {label}: mean per-seed AP (4 dp), per-dataset rank, mean rank")
    show = piv.round(4).astype(str) + " (" + ranks.astype(str) + ")"
    show["mean_rank"] = ranks.mean(1).round(2)
    print(show.sort_values("mean_rank").to_string())
    print(f"Friedman on mean per-seed AP: chi2 = {stat:.3f}, p = {p:.4f}; "
          f"on AP of mean scores: chi2 = {stat2:.3f}, p = {p2:.4f}")
    print("\nAP of seed-averaged scores:")
    print(piv2.round(4).to_string())
    return T


if __name__ == "__main__":
    o2 = ["none", "class_weights", "smote", "adasyn", "borderline", "smote_tomek", "smote_enn", "ec_smote"]
    T4 = table(lambda ds, m, s: f"{ds}_hgb_{m}_{s}.npz", o2, "table4")
    for ds in ["cc", "ieee"]:
        t = T4[T4.dataset == ds].set_index("method")
        for ref in ["none", "smote"]:
            print(f"{ds}: EC-SMOTE - {ref}: mean per-seed AP {t.loc['ec_smote','ap_mean_per_seed'] - t.loc[ref,'ap_mean_per_seed']:+.4f}; "
                  f"AP of mean scores {t.loc['ec_smote','ap_of_mean_scores'] - t.loc[ref,'ap_of_mean_scores']:+.4f}")
    T6 = table(lambda ds, m, s: f"o3_{ds}_{m}_{s}.npz", ["lr", "rf", "et", "hgb", "cshstack"], "table6")

    # head-to-head: strongest published pipeline per dataset under both statistics
    S = pd.read_csv(os.path.join(C.OUT_DIR, "compare_summary.csv"))
    S["p_corrected"] = corrected_p(S["p"])
    rows = []
    for ds in DS:
        y = data.get(ds)["yte"]
        for pl in S[S.dataset == ds].pipeline:
            files = [os.path.join(P, f"cmp_{ds}_{pl}_{s}.npz") for s in C.SEEDS]
            mean, sd, apm, n = ap_stats(files, y)
            rows.append(dict(dataset=ds, pipeline=pl, ap_mean_per_seed=mean, ap_sd=sd, ap_of_mean_scores=apm, n=n))
    H = pd.DataFrame(rows).merge(S[["dataset", "pipeline", "label", "diff_seedavg", "ci_lo", "ci_hi", "p",
                                     "p_corrected", "p_holm", "result"]], on=["dataset", "pipeline"])
    H.to_csv(os.path.join(C.OUT_DIR, "revA_h2h.csv"), index=False)
    print("\n=== Head-to-head: top 3 published pipelines per dataset")
    for ds in DS:
        h = H[H.dataset == ds].sort_values("ap_mean_per_seed", ascending=False).head(3)
        print(h[["dataset", "label", "ap_mean_per_seed", "ap_of_mean_scores", "diff_seedavg", "p_holm", "result"]]
              .round(4).to_string(index=False))
