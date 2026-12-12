"""Classical models behind one API: Random Forest, XGBoost, Logistic Regression, plus the
trivial baselines every result table needs (majority class, random)."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

MODEL_TYPES = ("random_forest", "xgboost", "logistic_regression")


class ClassicalModel:
    """``fit / predict / predict_proba`` wrapper with arbitrary (non-contiguous) class labels.

    ``fit`` optionally takes validation data, used only for XGBoost early stopping. Scalers are
    fitted on the training data only. ``balance=True`` applies class weighting (class weights
    for RF / LR, sample weights or ``scale_pos_weight`` for XGBoost).
    """

    def __init__(self, model_type: str, seed: int = 0, balance: bool = True, n_jobs: int = -1,
                 **kwargs: Any):
        if model_type not in MODEL_TYPES:
            raise ValueError(f"unknown model_type '{model_type}', expected one of {MODEL_TYPES}")
        self.model_type, self.seed, self.balance, self.n_jobs = model_type, seed, balance, n_jobs
        self.kwargs = dict(kwargs)
        self.model = None
        self.classes_: np.ndarray | None = None

    # ------------------------------------------------------------------ construction
    def _make(self, n_classes: int, y_enc: np.ndarray, has_val: bool):
        kw = dict(self.kwargs)
        if self.model_type == "random_forest":
            kw.setdefault("n_estimators", 300)
            if not self.balance:
                kw["class_weight"] = None
            return RandomForestClassifier(random_state=self.seed, n_jobs=self.n_jobs, **kw)
        if self.model_type == "logistic_regression":
            if not self.balance:
                kw["class_weight"] = None
            return make_pipeline(StandardScaler(),
                                 LogisticRegression(random_state=self.seed, **kw))
        from xgboost import XGBClassifier
        kw.setdefault("learning_rate", 0.05)
        kw.setdefault("max_depth", 6)
        rounds = kw.pop("early_stopping_rounds", 50)
        if not has_val:
            rounds = None
            kw["n_estimators"] = min(int(kw.get("n_estimators", 300)), 300)
        if n_classes == 2 and self.balance:
            pos = max(1, int((y_enc == 1).sum()))
            kw.setdefault("scale_pos_weight", float((y_enc == 0).sum()) / pos)
        return XGBClassifier(random_state=self.seed, n_jobs=self.n_jobs, tree_method="hist",
                             early_stopping_rounds=rounds, **kw)

    # ------------------------------------------------------------------ API
    def fit(self, X, y, X_val=None, y_val=None, sample_weight=None) -> "ClassicalModel":
        X, y = np.asarray(X, dtype=np.float32), np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:  # degenerate training set: constant predictor
            self.model = None
            return self
        y_enc = np.searchsorted(self.classes_, y)
        has_val = False
        if self.model_type == "xgboost" and X_val is not None and len(X_val):
            y_val = np.asarray(y_val)
            keep = np.isin(y_val, self.classes_)   # early stopping cannot score unseen classes
            has_val = bool(keep.sum() >= 2)
        self.model = self._make(len(self.classes_), y_enc, has_val)
        if self.model_type == "xgboost":
            sw = sample_weight
            if sw is None and self.balance and len(self.classes_) > 2:
                sw = compute_sample_weight("balanced", y_enc)
            fit_kw: dict[str, Any] = {"sample_weight": sw, "verbose": False}
            if has_val:
                Xv = np.asarray(X_val, dtype=np.float32)[keep]
                fit_kw["eval_set"] = [(Xv, np.searchsorted(self.classes_, y_val[keep]))]
            self.model.fit(X, y_enc, **fit_kw)
        elif self.model_type == "logistic_regression":
            self.model.fit(X, y_enc, logisticregression__sample_weight=sample_weight)
        else:
            self.model.fit(X, y_enc, sample_weight=sample_weight)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """``[n, len(classes_)]`` probabilities, columns aligned with ``classes_``."""
        X = np.asarray(X, dtype=np.float32)
        if self.model is None:
            return np.ones((len(X), 1), dtype=np.float64)
        return np.asarray(self.model.predict_proba(X), dtype=np.float64)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def positive_proba(self, X) -> np.ndarray:
        """Probability of class ``1`` for binary problems."""
        proba = self.predict_proba(X)
        idx = np.nonzero(self.classes_ == 1)[0]
        return proba[:, idx[0]] if len(idx) else np.zeros(len(proba))

    @property
    def feature_importances_(self) -> np.ndarray | None:
        m = self.model
        return getattr(m, "feature_importances_", None) if m is not None else None


class MajorityBaseline:
    """Always predicts the most frequent training class."""

    def fit(self, X, y) -> "MajorityBaseline":
        vals, counts = np.unique(np.asarray(y), return_counts=True)
        self.classes_ = vals
        self.label_ = vals[np.argmax(counts)]
        self.prior_ = counts / counts.sum()
        return self

    def predict(self, X) -> np.ndarray:
        return np.full(len(X), self.label_)

    def predict_proba(self, X) -> np.ndarray:
        return np.tile(self.prior_, (len(X), 1))


class RandomBaseline:
    """Seeded random predictions: ``uniform`` over the training classes or ``prior``-weighted
    (prevalence-rate random)."""

    def __init__(self, strategy: str = "uniform", seed: int = 0):
        if strategy not in ("uniform", "prior"):
            raise ValueError(strategy)
        self.strategy, self.seed = strategy, seed

    def fit(self, X, y) -> "RandomBaseline":
        vals, counts = np.unique(np.asarray(y), return_counts=True)
        self.classes_ = vals
        self.p_ = (np.full(len(vals), 1.0 / len(vals)) if self.strategy == "uniform"
                   else counts / counts.sum())
        return self

    def predict(self, X) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        return rng.choice(self.classes_, size=len(X), p=self.p_)

    def predict_proba(self, X) -> np.ndarray:
        return np.tile(self.p_, (len(X), 1))
