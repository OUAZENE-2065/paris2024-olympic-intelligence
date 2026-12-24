"""PodiumNet: the production athlete-level medal-probability model.

Architecture (stacked generalisation, see architecture.md):

    raw athlete row ──► feature store join ──► 4 heterogeneous base learners
        LightGBM (tuned, tree prep) · XGBoost (tree prep) · ExtraTrees (linear prep) · LogReg (linear prep)
                       │ out-of-fold (GroupKFold by NOC×discipline) logits
                       ▼
               meta-learner: logistic regression on base logits
                       ▼
               optional calibrator (none | platt | isotonic; E7/E8 pick "none":
               the LR meta-learner is already a Platt-style calibrator)  ──► P(medal)
                                                        + model-agreement (std of base probs)
                                         + SHAP contributions (LightGBM TreeSHAP)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from olympics.models.common import make_pipeline

DEFAULT_BASES = ("lightgbm", "xgboost", "extra_trees", "logreg")  # winner of experiment E7


def _logit(p):
    return logit(np.clip(p, 1e-4, 1 - 1e-4))


class _Platt:
    def fit(self, p, y):
        self.lr = LogisticRegression().fit(_logit(p)[:, None], y)
        return self

    def predict(self, p):
        return self.lr.predict_proba(_logit(np.asarray(p))[:, None])[:, 1]


class PodiumNet:
    def __init__(self, bases=DEFAULT_BASES, base_params: dict | None = None, calibration: str = "none"):
        self.bases = list(bases)
        self.base_params = base_params or {}
        self.calibration = calibration
        self.models_: dict = {}

    def _calibrate(self, p):
        return self.calibrator_.predict(p) if self.calibrator_ is not None else p

    def _factory(self, name):
        pipe = make_pipeline(name)
        if name in self.base_params:
            pipe.set_params(**{f"model__{k}": v for k, v in self.base_params[name].items()})
        return pipe

    def fit(self, X: pd.DataFrame, y, splits):
        y = np.asarray(y)
        oof = np.zeros((len(X), len(self.bases)))
        for j, name in enumerate(self.bases):
            for tr, te in splits:
                m = self._factory(name).fit(X.iloc[tr], y[tr])
                oof[te, j] = m.predict_proba(X.iloc[te])[:, 1]
        self.oof_base_ = oof
        self.meta_ = LogisticRegression(C=1.0).fit(_logit(oof), y)
        meta_oof = self.meta_.predict_proba(_logit(oof))[:, 1]
        self.calibrator_ = None
        if self.calibration == "isotonic":
            self.calibrator_ = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999).fit(meta_oof, y)
        elif self.calibration == "platt":
            self.calibrator_ = _Platt().fit(meta_oof, y)
        self.oof_ = self._calibrate(meta_oof)
        for name in self.bases:  # refit every base learner on all data
            self.models_[name] = self._factory(name).fit(X, y)
        return self

    def base_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([self.models_[n].predict_proba(X)[:, 1] for n in self.bases])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.meta_.predict_proba(_logit(self.base_proba(X)))[:, 1]
        return self._calibrate(raw)

    def predict_detailed(self, X: pd.DataFrame) -> pd.DataFrame:
        base = self.base_proba(X)
        out = pd.DataFrame(base, columns=[f"p_{n}" for n in self.bases], index=X.index)
        out["p_medal"] = self._calibrate(self.meta_.predict_proba(_logit(base))[:, 1])
        out["agreement"] = 1 - np.clip(base.std(axis=1) / 0.5, 0, 1)
        return out

    def explain(self, X: pd.DataFrame, top: int = 10) -> pd.DataFrame:
        """TreeSHAP contributions (log-odds) from the LightGBM base learner."""
        pipe = self.models_["lightgbm"]
        Z = pipe.named_steps["prep"].transform(X)
        names = pipe.named_steps["prep"].get_feature_names_out()
        contrib = pipe.named_steps["model"].booster_.predict(Z, pred_contrib=True)
        df = pd.DataFrame(contrib[:, :-1], columns=names)
        row = df.iloc[0]
        vals = pd.DataFrame({"feature": names, "value": np.asarray(Z[0]).ravel(), "shap": row.values})
        vals["abs"] = vals["shap"].abs()
        vals.attrs["base_value"] = float(contrib[0, -1])
        return vals.sort_values("abs", ascending=False).head(top).drop(columns="abs")
