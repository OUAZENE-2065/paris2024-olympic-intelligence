"""MedalCast: NOC-level medal-count forecaster with conformal prediction intervals.

Hybrid design:
  * top-down: count regressors (Poisson / Tweedie GBM, Poisson GLM, hurdle) on
    delegation descriptors;
  * bottom-up: the sum of athlete-level P(medal) from a country-blind athlete model
    (GroupKFold by NOC, so a country never scores itself);
  * normalised split-conformal intervals: |y - ŷ| / sqrt(ŷ + 1) quantiles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from olympics.config import SEED


def lgbm_poisson(**kw):
    p = dict(objective="poisson", n_estimators=400, learning_rate=0.03, num_leaves=7, min_child_samples=5,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, random_state=SEED)
    p.update(kw)
    return LGBMRegressor(**p)


def lgbm_tweedie(**kw):
    return lgbm_poisson(objective="tweedie", tweedie_variance_power=1.3, **kw)


def poisson_glm():
    return make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.5, max_iter=2000))


class Hurdle:
    """P(y>0) * E[y | y>0]  - handles the 114 NOCs with zero medals explicitly."""

    def __init__(self):
        self.clf = LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=5,
                                  verbose=-1, random_state=SEED)
        self.reg = lgbm_poisson()

    def fit(self, X, y):
        y = np.asarray(y)
        self.clf.fit(X, (y > 0).astype(int))
        self.reg.fit(X[y > 0], y[y > 0])
        return self

    def predict(self, X):
        return self.clf.predict_proba(X)[:, 1] * np.maximum(self.reg.predict(X), 1.0)


class MedalCast:
    """Production model (winner of experiment C1): blend of two exposure-offset Poisson GBMs
    (exposure = delegation size, and = bottom-up expected medallists) + conformal band."""

    def __init__(self, features: list[str], alphas=(0.8, 0.9)):
        assert "deleg_size" in features and "bottom_up" in features
        self.features = features
        self.alphas = alphas

    def _members(self):
        return [ExposureGBM(self.features.index("deleg_size")), ExposureGBM(self.features.index("bottom_up"))]

    def fit(self, df: pd.DataFrame, y, splits):
        X = df[self.features].fillna(0).values
        y = np.asarray(y, dtype=float)
        oof = np.zeros(len(y))
        for tr, te in splits:
            preds = [m.fit(X[tr], y[tr]).predict(X[te]) for m in self._members()]
            oof[te] = np.mean(preds, axis=0)
        self.oof_ = oof
        scores = np.abs(y - oof) / np.sqrt(oof + 1)
        n = len(scores)
        self.q_ = {a: float(np.quantile(scores, min(1, np.ceil((n + 1) * a) / n))) for a in self.alphas}
        self.members_ = [m.fit(X, y) for m in self._members()]
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.features].fillna(0).values
        mu = np.clip(np.mean([m.predict(X) for m in self.members_], axis=0), 0, None)
        out = pd.DataFrame({"pred": mu}, index=df.index)
        for a, q in self.q_.items():
            half = q * np.sqrt(mu + 1)
            out[f"lo{int(a*100)}"] = np.clip(mu - half, 0, None)
            out[f"hi{int(a*100)}"] = mu + half
        return out


class ExposureGBM:
    """Poisson GBM with a log-exposure offset: learns a *rate* correction on top of
    E[y] ∝ exposure (delegation size, or the bottom-up expected medallists).

    `exposure_idx` is the column of X holding the exposure variable.
    """

    def __init__(self, exposure_idx: int, **kw):
        self.exposure_idx = exposure_idx
        self.kw = dict(n_estimators=300, learning_rate=0.02, num_leaves=5, min_child_samples=8,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0)
        self.kw.update(kw)

    def _offset(self, X):
        return np.log(np.clip(X[:, self.exposure_idx], 1e-3, None) * self.ratio_)

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.ratio_ = max(y.sum(), 1e-3) / np.clip(X[:, self.exposure_idx], 1e-3, None).sum()
        self.model_ = lgbm_poisson(**self.kw)
        self.model_.fit(X, y, init_score=self._offset(X))
        return self

    def predict(self, X):
        return np.exp(self.model_.predict(X, raw_score=True) + self._offset(X))


class ScaledExposure:
    """Baseline: y ≈ ratio * exposure (ratio fitted on train)."""

    def __init__(self, exposure_idx: int):
        self.exposure_idx = exposure_idx

    def fit(self, X, y):
        self.ratio_ = np.sum(y) / np.clip(X[:, self.exposure_idx], 1e-3, None).sum()
        return self

    def predict(self, X):
        return X[:, self.exposure_idx] * self.ratio_
