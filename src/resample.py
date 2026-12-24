"""Imbalance-handling methods, implemented with numpy + scikit-learn only.

All methods take the TRAINING split only and return (X, y, info).
Distances use features standardised with training statistics; synthetic rows are
generated in the original feature space (linear interpolation is scale-invariant).
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

import config as C


def _scaler(X):
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    return lambda A: (A - mu) / sd


def _n_needed(y, ratio):
    n_maj, n_min = (y == 0).sum(), (y == 1).sum()
    return max(int(ratio * n_maj) - n_min, 0)


def _interpolate(Xmin, seeds_idx, nn_idx, rng):
    """For each seed row pick one of its minority neighbours and interpolate."""
    pick = nn_idx[seeds_idx, rng.integers(0, nn_idx.shape[1], len(seeds_idx))]
    gap = rng.random((len(seeds_idx), 1)).astype(np.float32)
    return Xmin[seeds_idx] + gap * (Xmin[pick] - Xmin[seeds_idx])


def _minority_nn(Xmin_s, k):
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(Xmin_s))).fit(Xmin_s)
    return nn.kneighbors(Xmin_s, return_distance=False)[:, 1:]


# ------------------------------------------------------------------ methods
def none(X, y, seed, **kw):
    return X, y, {}


def smote(X, y, seed, ratio=C.SAMPLING_RATIO, k=C.SMOTE_K, n_new=None, **kw):
    rng = np.random.default_rng(seed)
    sc = _scaler(X)
    Xmin = X[y == 1]
    n_new = _n_needed(y, ratio) if n_new is None else n_new
    nn_idx = _minority_nn(sc(Xmin), k)
    seeds_idx = rng.integers(0, len(Xmin), n_new)
    Xs = _interpolate(Xmin, seeds_idx, nn_idx, rng)
    return np.vstack([X, Xs]), np.concatenate([y, np.ones(n_new, np.int8)]), {"synthetic": n_new}


def _danger_weights(X, y, sc, m=10):
    """Share of majority neighbours (in the full training set) of each minority row."""
    Xs = sc(X)
    nn = NearestNeighbors(n_neighbors=m + 1).fit(Xs)
    idx = nn.kneighbors(Xs[y == 1], return_distance=False)[:, 1:]
    return (y[idx] == 0).mean(1)


def adasyn(X, y, seed, ratio=C.SAMPLING_RATIO, k=C.SMOTE_K, **kw):
    rng = np.random.default_rng(seed)
    sc = _scaler(X)
    Xmin = X[y == 1]
    r = _danger_weights(X, y, sc, m=k)
    w = r / r.sum() if r.sum() > 0 else np.full(len(r), 1 / len(r))
    n_new = _n_needed(y, ratio)
    seeds_idx = rng.choice(len(Xmin), n_new, p=w)
    nn_idx = _minority_nn(sc(Xmin), k)
    Xs = _interpolate(Xmin, seeds_idx, nn_idx, rng)
    return np.vstack([X, Xs]), np.concatenate([y, np.ones(n_new, np.int8)]), {"synthetic": n_new}


def borderline(X, y, seed, ratio=C.SAMPLING_RATIO, k=C.SMOTE_K, m=10, **kw):
    """Borderline-SMOTE1: seeds are minority rows in danger (m/2 <= majority neighbours < m)."""
    rng = np.random.default_rng(seed)
    sc = _scaler(X)
    Xmin = X[y == 1]
    r = _danger_weights(X, y, sc, m=m)
    danger = np.flatnonzero((r >= 0.5) & (r < 1.0))
    if len(danger) == 0:
        danger = np.arange(len(Xmin))
    n_new = _n_needed(y, ratio)
    nn_idx = _minority_nn(sc(Xmin), k)
    seeds_idx = rng.choice(danger, n_new)
    Xs = _interpolate(Xmin, seeds_idx, nn_idx, rng)
    return np.vstack([X, Xs]), np.concatenate([y, np.ones(n_new, np.int8)]), {"synthetic": n_new, "danger_seeds": int(len(danger))}


def _clean(X, y, sc, mode, k_cand=10, chunk=4096):
    """Remove majority rows by ENN (k=3 majority vote) or Tomek links, searched near the minority.

    Only majority rows that are among the k_cand nearest majority neighbours of some
    minority row can be affected in practice; the search is restricted to them for speed
    (documented approximation)."""
    Xs = sc(X)
    maj = np.flatnonzero(y == 0)
    mino = np.flatnonzero(y == 1)
    nn_maj = NearestNeighbors(n_neighbors=k_cand).fit(Xs[maj])
    cand = np.unique(maj[nn_maj.kneighbors(Xs[mino], return_distance=False).ravel()])
    nn_all = NearestNeighbors(n_neighbors=4).fit(Xs)
    if mode == "enn":
        drop = []
        for s in range(0, len(cand), chunk):
            c = cand[s:s + chunk]
            idx = nn_all.kneighbors(Xs[c], return_distance=False)[:, 1:4]
            drop.append(c[(y[idx] == 1).sum(1) >= 2])
        drop = np.concatenate(drop) if drop else np.array([], int)
    else:  # tomek
        nn1 = nn_all.kneighbors(Xs[mino], n_neighbors=2, return_distance=False)[:, 1]
        maj_nb = nn1[y[nn1] == 0]
        min_src = mino[y[nn1] == 0]
        back = nn_all.kneighbors(Xs[maj_nb], n_neighbors=2, return_distance=False)[:, 1]
        drop = np.unique(maj_nb[back == min_src])
    keep = np.ones(len(y), bool)
    keep[drop] = False
    return X[keep], y[keep], int(len(drop))


def smote_enn(X, y, seed, **kw):
    X2, y2, info = smote(X, y, seed)
    X3, y3, d = _clean(X2, y2, _scaler(X), "enn")
    return X3, y3, {**info, "majority_removed": d}


def smote_tomek(X, y, seed, **kw):
    X2, y2, info = smote(X, y, seed)
    X3, y3, d = _clean(X2, y2, _scaler(X), "tomek")
    return X3, y3, {**info, "majority_removed": d}


# ------------------------------------------------------------- EC-SMOTE v2
def _occlusion_attr(model, A, base):
    """Local attribution: score drop when one feature is set to its training median."""
    p0 = model.predict_proba(A)[:, 1]
    out = np.empty(A.shape, np.float32)
    for j in range(A.shape[1]):
        Aj = A.copy()
        Aj[:, j] = base[j]
        out[:, j] = p0 - model.predict_proba(Aj)[:, 1]
    return out, p0


def ec_smote(X, y, seed, ratio=C.SAMPLING_RATIO, k=C.SMOTE_K, filters=("F1", "F2", "F3"),
             oversample_factor=3, **kw):
    """Explanation-Consistent SMOTE (v2, redesigned F3).

    Candidates are ordinary SMOTE points (oversample_factor x the number needed).
    F1 safety:      keep a candidate if >= 2 of its 5 nearest REAL training rows are frauds.
    F2 confidence:  keep if a pilot model (3-fold out-of-fold, class-weighted HGB) scores it
                    at least the 20th percentile of the out-of-fold scores of real frauds.
    F3 consistency: keep if its occlusion-attribution vector has cosine similarity to the mean
                    attribution of its 5 nearest real frauds >= the median of the same
                    similarity computed for real frauds themselves (leave-one-out).
                    Real-fraud attributions come from out-of-fold pilot models, so no
                    validation or test data is used.
    The needed number of survivors is sampled; if fewer survive, all survivors are used.
    """
    rng = np.random.default_rng(seed)
    sc = _scaler(X)
    n_need = _n_needed(y, ratio)
    Xc, _, _ = smote(X, y, seed + 1000, n_new=n_need * oversample_factor)
    cand = Xc[len(X):]
    keep = np.ones(len(cand), bool)
    info = {"candidates": int(len(cand))}
    mino = np.flatnonzero(y == 1)
    base = np.median(X, axis=0)

    if "F1" in filters:
        nn = NearestNeighbors(n_neighbors=5).fit(sc(X))
        idx = nn.kneighbors(sc(cand), return_distance=False)
        f1 = (y[idx] == 1).sum(1) >= 2
        keep &= f1
        info["F1_pass"] = float(f1.mean())

    if "F2" in filters or "F3" in filters:
        oof = np.zeros(len(y), np.float32)
        fold_of = np.zeros(len(y), int)
        models = []
        skf = StratifiedKFold(3, shuffle=True, random_state=seed)
        for f, (a, b) in enumerate(skf.split(X, y)):
            m = HistGradientBoostingClassifier(max_iter=150, class_weight="balanced",
                                               random_state=seed).fit(X[a], y[a])
            oof[b] = m.predict_proba(X[b])[:, 1]
            fold_of[b] = f
            models.append(m)
        cand_score = np.mean([m.predict_proba(cand)[:, 1] for m in models], axis=0)

    if "F2" in filters:
        thr = np.quantile(oof[mino], 0.20)
        f2 = cand_score >= thr
        keep &= f2
        info["F2_pass"] = float(f2.mean())

    if "F3" in filters:
        # attributions of real frauds from the model that did NOT see them
        A_real = np.zeros((len(mino), X.shape[1]), np.float32)
        for f, m in enumerate(models):
            sel = fold_of[mino] == f
            if sel.any():
                A_real[sel], _ = _occlusion_attr(m, X[mino[sel]], base)
        live = np.flatnonzero(keep)                      # only score candidates still alive
        A_c = np.zeros((len(cand), X.shape[1]), np.float32)
        if len(live):
            A_c[live] = np.mean([_occlusion_attr(m, cand[live], base)[0] for m in models], axis=0)

        def unit(A):
            n = np.linalg.norm(A, axis=1, keepdims=True)
            return A / np.where(n == 0, 1, n)

        Xr = sc(X[mino])
        nnr = NearestNeighbors(n_neighbors=6).fit(Xr)
        idx_r = nnr.kneighbors(Xr, return_distance=False)[:, 1:]          # leave-one-out
        ref_sim = (unit(A_real) * unit(A_real[idx_r].mean(1))).sum(1)
        tau = float(np.median(ref_sim))
        f3 = np.zeros(len(cand), bool)
        if len(live):
            idx_c = nnr.kneighbors(sc(cand[live]), n_neighbors=5, return_distance=False)
            sim = (unit(A_c[live]) * unit(A_real[idx_c].mean(1))).sum(1)
            f3[live] = sim >= tau
        keep &= f3
        info["F3_tau"] = tau

    surv = np.flatnonzero(keep)
    info["survivors"] = int(len(surv))
    info["rejection_rate"] = float(1 - len(surv) / len(cand))
    take = rng.choice(surv, min(n_need, len(surv)), replace=False) if len(surv) else np.array([], int)
    info["synthetic"] = int(len(take))
    Xs = cand[take]
    return np.vstack([X, Xs]), np.concatenate([y, np.ones(len(take), np.int8)]), info


METHODS = {
    "none": none,
    "class_weights": none,         # handled by the model (class_weight="balanced")
    "smote": smote,
    "adasyn": adasyn,
    "borderline": borderline,
    "smote_enn": smote_enn,
    "smote_tomek": smote_tomek,
    "ec_smote": ec_smote,
}
