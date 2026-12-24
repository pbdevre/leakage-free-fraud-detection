"""Detectors for Objective 3: LR, RF, ET, HGB and CS-HStack (ours).

CS-HStack = Cost-Sensitive Hybrid Stacking.
  Base learners (diverse inductive biases):
    - HGB, no resampling (gradient boosting)
    - HGB trained on EC-SMOTE data (boosting on explanation-consistent synthetic frauds)
    - Extra Trees (100 trees), class-balanced (randomised bagging)
    - Logistic regression, class-balanced, standardised (linear)
  Meta-learner: logistic regression on the base learners' out-of-fold logits, with a
  fraud-class cost weight w (cost of a missed fraud relative to a false alarm) chosen on the
  validation split from {1, 5, 20}. Out-of-fold predictions come from 2-fold stratified CV
  on the training split only; base learners are then refit on the full training split.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score

from resample import ec_smote


def lr(seed):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))


def rf(seed):
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_features="sqrt",
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=seed)


def et(seed):
    return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, max_features="sqrt",
                                class_weight="balanced", n_jobs=-1, random_state=seed)


def hgb(seed, params=None):
    p = dict(max_iter=400, early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
             l2_regularization=1.0, learning_rate=0.1, max_leaf_nodes=31, random_state=seed)
    p.update(params or {})
    return HistGradientBoostingClassifier(**p)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class ECHGB:
    """HGB trained on EC-SMOTE-augmented data (resampling happens inside fit, on training data only)."""

    def __init__(self, seed, params=None):
        self.seed, self.params = seed, params

    def fit(self, X, y):
        Xr, yr, self.info_ = ec_smote(X, y, self.seed)
        self.m_ = hgb(self.seed, self.params).fit(Xr, yr)
        return self

    def predict_proba(self, X):
        return self.m_.predict_proba(X)


class CSHStack:
    def __init__(self, seed, hgb_params=None, ec_params=None, weights=(1, 5, 20)):
        self.seed, self.hgb_params, self.ec_params, self.weights = seed, hgb_params, ec_params, weights

    def _bases(self):
        et100 = lambda: ExtraTreesClassifier(n_estimators=100, min_samples_leaf=2, max_features="sqrt",
                                             class_weight="balanced", n_jobs=-1, random_state=self.seed)
        return [lambda: hgb(self.seed, self.hgb_params), lambda: ECHGB(self.seed, self.ec_params),
                et100, lambda: lr(self.seed)]

    def fit(self, X, y, X_val, y_val):
        makers = self._bases()
        oof = np.zeros((len(y), len(makers)))
        for a, b in StratifiedKFold(2, shuffle=True, random_state=self.seed).split(X, y):
            for j, mk in enumerate(makers):
                oof[b, j] = mk().fit(X[a], y[a]).predict_proba(X[b])[:, 1]
        self.bases_ = [mk().fit(X, y) for mk in makers]
        Zva = self._z(X_val)
        self.oof_, self.Zva_ = oof, Zva
        best = None
        for w in self.weights:              # cost weight chosen on validation PR-AUC
            meta = LogisticRegression(max_iter=1000, class_weight={0: 1, 1: w}).fit(_logit(oof), y)
            v = average_precision_score(y_val, meta.predict_proba(Zva)[:, 1])
            if best is None or v > best[0]:
                best = (v, w, meta)
        self.val_ap_, self.w_, self.meta_ = best
        return self

    def _z(self, X):
        return _logit(np.column_stack([m.predict_proba(X)[:, 1] for m in self.bases_]))

    def predict_proba(self, X):
        return self.meta_.predict_proba(self._z(X))

    def base_scores(self, X):
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.bases_])


class BudgetCSHStack:
    """Budget-aware CS-HStack (pre-specified 30 Nov 2026, before any of its results were seen).

    Reuses a fitted CSHStack's out-of-fold and validation base scores. Candidate meta-learners:
      cost weight w in {1, 5, 20, 50}  x  training rows in {all OOF rows, the review region only}
    where the review region = OOF rows whose mean base score is in the top 5 x budget share.
    The candidate with the highest validation RECALL AT THE REVIEW BUDGET is chosen
    (ties broken by validation PR-AUC). The goal is the bank's operating metric, not overall ranking.
    """

    def __init__(self, stack, budget):
        self.s, self.budget = stack, budget

    def fit(self, y, y_val):
        from metrics import at_budget
        Zo, Zv = _logit(self.s.oof_), self.s.Zva_
        region = Zo.mean(1) >= np.quantile(Zo.mean(1), 1 - min(0.5, 5 * self.budget))
        best = None
        for focus in ("all", "region"):
            rows = np.ones(len(y), bool) if focus == "all" else region
            if y[rows].min() == y[rows].max():
                continue
            for w in (1, 5, 20, 50):
                meta = LogisticRegression(max_iter=1000, class_weight={0: 1, 1: w}).fit(Zo[rows], y[rows])
                pv = meta.predict_proba(Zv)[:, 1]
                key = (at_budget(y_val, pv, self.budget)["recall_at_budget"], average_precision_score(y_val, pv))
                if best is None or key > best[0]:
                    best = (key, w, focus, meta)
        self.val_key_, self.w_, self.focus_, self.meta_ = best
        return self

    def predict_proba(self, X):
        return self.meta_.predict_proba(self.s._z(X))
