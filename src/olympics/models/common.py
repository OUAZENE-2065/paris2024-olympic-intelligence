"""Shared preprocessing, model zoo and metrics for the athlete-level medal model."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,
                             roc_auc_score)
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from olympics.config import SEED
from olympics.features.build import NUM_FEATURES, TEXT_FEATURE

warnings.filterwarnings("ignore", category=UserWarning)


class GroupTargetEncoder(BaseEstimator, TransformerMixin):
    """Leakage-aware smoothed target encoder.

    sklearn's TargetEncoder cross-fits with plain KFold, so a row's encoding is computed
    from its *teammates* (same NOC x discipline share the label) -> optimistic signal the
    model over-trusts. Here the cross-fitting folds are grouped by NOC x discipline,
    built from the encoded columns themselves, so no extra argument has to be threaded
    through the Pipeline.
    """

    def __init__(self, group_cols=("country_code", "discipline"), smoothing: float = 20.0, n_splits: int = 5):
        self.group_cols = group_cols
        self.smoothing = smoothing
        self.n_splits = n_splits

    def _encode(self, X, y):
        prior = float(np.mean(y))
        maps = {}
        for c in X.columns:
            st = pd.DataFrame({"k": X[c].values, "y": y}).groupby("k")["y"].agg(["sum", "count"])
            maps[c] = (st["sum"] + self.smoothing * prior) / (st["count"] + self.smoothing)
        return prior, maps

    def _apply(self, X, prior, maps):
        return np.column_stack([X[c].map(maps[c]).astype(float).fillna(prior).values for c in X.columns])

    def fit(self, X, y):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.prior_, self.maps_ = self._encode(X, np.asarray(y))
        return self

    def transform(self, X):
        return self._apply(pd.DataFrame(X, columns=self.columns_), self.prior_, self.maps_)

    def fit_transform(self, X, y=None, **_):
        X = pd.DataFrame(X)
        y = np.asarray(y)
        self.fit(X, y)
        groups = X[list(self.group_cols)].astype(str).agg("|".join, axis=1).values
        out = np.zeros((len(X), X.shape[1]))
        for tr, te in GroupKFold(self.n_splits).split(X, y, groups):
            prior, maps = self._encode(X.iloc[tr], y[tr])
            out[te] = self._apply(X.iloc[te], prior, maps)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array([f"te_{c}" for c in self.columns_])


def make_preprocessor(kind: str = "tree", num_features=None, text: bool = True, target_enc="group",
                      svd_dim: int = 16) -> ColumnTransformer:
    """kind='tree' keeps NaNs (GBMs handle them); kind='linear' imputes + scales.
    target_enc: "group" (leakage-aware, default) | "naive" (sklearn KFold) | False."""
    num = list(num_features if num_features is not None else NUM_FEATURES)
    num_pipe = "passthrough" if kind == "tree" else Pipeline(
        [("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]
    )
    parts = [
        ("num", num_pipe, num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False),
         ["discipline", "continent"]),
    ]
    if target_enc == "naive":
        parts.append(("te", TargetEncoder(target_type="binary", cv=KFold(5, shuffle=True, random_state=SEED)),
                      ["country_code", "discipline"]))
    elif target_enc:
        parts.append(("te", GroupTargetEncoder(), ["country_code", "discipline"]))
    if text:
        parts.append(("txt", Pipeline([
            ("tfidf", TfidfVectorizer(min_df=5, max_features=20000, ngram_range=(1, 2), sublinear_tf=True)),
            ("svd", TruncatedSVD(n_components=svd_dim, random_state=SEED)),
        ]), TEXT_FEATURE))
    return ColumnTransformer(parts, verbose_feature_names_out=False)


def model_zoo(pos_weight: float = 1.0) -> dict:
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from xgboost import XGBClassifier

    return {
        "logreg": ("linear", LogisticRegression(C=0.5, max_iter=3000)),
        "random_forest": ("linear", RandomForestClassifier(n_estimators=400, min_samples_leaf=3, n_jobs=-1,
                                                           random_state=SEED)),
        "extra_trees": ("linear", ExtraTreesClassifier(n_estimators=400, min_samples_leaf=3, n_jobs=-1,
                                                       random_state=SEED)),
        "hist_gb": ("tree", HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                                           l2_regularization=1.0, random_state=SEED)),
        "lightgbm": ("tree", LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=31,
                                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                            reg_lambda=1.0, verbose=-1, random_state=SEED)),
        "xgboost": ("tree", XGBClassifier(n_estimators=500, learning_rate=0.03, max_depth=5, subsample=0.8,
                                          colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1,
                                          random_state=SEED)),
        "catboost": ("tree", CatBoostClassifier(iterations=800, learning_rate=0.05, depth=6, verbose=0,
                                                random_seed=SEED, thread_count=-1)),
        "mlp": ("linear", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-1, early_stopping=True,
                                        max_iter=400, random_state=SEED)),
    }


def make_pipeline(name: str, **prep_kw) -> Pipeline:
    kind, est = model_zoo()[name]
    return Pipeline([("prep", make_preprocessor(kind, **prep_kw)), ("model", est)])


def expected_calibration_error(y, p, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def binary_metrics(y, p, threshold: float = 0.5) -> dict:
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "f1@0.5": float(f1_score(y, p >= threshold)),
    }


def oof_predict(pipe_factory, X: pd.DataFrame, y, splits) -> np.ndarray:
    """Out-of-fold probabilities for a list of (train_idx, test_idx) splits."""
    oof = np.full(len(X), np.nan)
    for tr, te in splits:
        pipe = pipe_factory()
        pipe.fit(X.iloc[tr], y[tr])
        oof[te] = pipe.predict_proba(X.iloc[te])[:, 1]
    return oof
