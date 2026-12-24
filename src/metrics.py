"""Metrics used in Papers A and B (see protocol section 6)."""
import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             matthews_corrcoef, f1_score)


def best_f1_threshold(y_val, s_val):
    p, r, t = precision_recall_curve(y_val, s_val)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    i = int(np.nanargmax(f1[:-1])) if len(t) else 0
    return float(t[i]) if len(t) else 0.5


def at_budget(y, s, budget, amt=None):
    """Recall / precision when the top `budget` share of transactions is reviewed."""
    k = max(1, int(np.ceil(budget * len(y))))
    top = np.argpartition(-s, k - 1)[:k]
    tp = int(y[top].sum())
    out = {"recall_at_budget": tp / max(1, int(y.sum())), "precision_at_budget": tp / k, "k": k}
    out["dollar_recall_at_budget"] = np.nan
    if amt is not None:
        fraud_amt = amt[y == 1].sum()
        out["dollar_recall_at_budget"] = float(amt[top][y[top] == 1].sum() / fraud_amt) if fraud_amt > 0 else np.nan
    return out


def evaluate(y_te, s_te, y_va, s_va, budget, amt_te=None):
    thr = best_f1_threshold(y_va, s_va)
    pred = (s_te >= thr).astype(int)
    res = {
        "pr_auc": float(average_precision_score(y_te, s_te)),
        "roc_auc": float(roc_auc_score(y_te, s_te)),
        "val_pr_auc": float(average_precision_score(y_va, s_va)),
        "f1": float(f1_score(y_te, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_te, pred)),
        "threshold_f1": thr,
    }
    res.update(at_budget(y_te, s_te, budget, amt_te))
    return res


def _weighted_ap(y_sorted, w_sorted):
    """Average precision for rows already sorted by score (descending), with bootstrap counts as weights."""
    tp = np.cumsum(w_sorted * y_sorted)
    fp = np.cumsum(w_sorted * (1 - y_sorted))
    prec = tp / np.maximum(tp + fp, 1e-12)
    pos_w = w_sorted * y_sorted
    return float((pos_w * prec).sum() / max(pos_w.sum(), 1e-12))


def paired_bootstrap(y, s_a, s_b, n=1000, seed=0):
    """Stratified paired bootstrap of PR-AUC(a) - PR-AUC(b). Returns (mean diff, 95% CI, p two-sided).

    Resampling is done with multinomial counts used as weights (equivalent to drawing rows
    with replacement), which avoids re-sorting large test sets 1,000 times."""
    rng = np.random.default_rng(seed)
    y = y.astype(np.float64)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    oa, ob = np.argsort(-s_a, kind="mergesort"), np.argsort(-s_b, kind="mergesort")
    ya, yb = y[oa], y[ob]
    diffs = np.empty(n)
    for i in range(n):
        w = np.zeros(len(y))
        w[pos] = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)))
        w[neg] = rng.multinomial(len(neg), np.full(len(neg), 1 / len(neg)))
        diffs[i] = _weighted_ap(ya, w[oa]) - _weighted_ap(yb, w[ob])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(diffs.mean()), (float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))), float(min(1.0, p))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
