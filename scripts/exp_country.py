"""Experiments for the NOC-level medal-count forecaster (M2 / MedalCast)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance, mean_squared_error
from sklearn.model_selection import GroupKFold, RepeatedKFold
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from olympics.config import REPORTS_DIR, SEED  # noqa: E402
from olympics.data.loader import load_warehouse  # noqa: E402
from olympics.features.build import (COUNTRY_FEATURES, build_feature_store, country_frame,  # noqa: E402
                                     training_frame)
from olympics.models.common import make_pipeline, oof_predict  # noqa: E402
from olympics.models.country import (ExposureGBM, Hurdle, MedalCast, ScaledExposure, lgbm_poisson,
                                     lgbm_tweedie, poisson_glm)  # noqa: E402
from olympics.tracking import wandb_utils as wb  # noqa: E402

OUT = REPORTS_DIR / "country_experiments.json"


def reg_metrics(y, p):
    p = np.clip(p, 1e-6, None)
    top = np.argsort(-y)[:20]
    return {"mae": float(mean_absolute_error(y, p)), "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "spearman": float(spearmanr(y, p).statistic), "poisson_dev": float(mean_poisson_deviance(y, p)),
            "mae_top20": float(mean_absolute_error(y[top], p[top]))}


def bottom_up_feature(w, fs):
    """Country-blind athlete model -> expected number of medallists per NOC (no self-leakage)."""
    X, y, _, a = training_frame(w, fs)
    splits = list(GroupKFold(5).split(X, y, a["country_code"]))
    oof = oof_predict(lambda: make_pipeline("lightgbm", target_enc=False), X, y, splits)
    return pd.Series(oof, index=a["country_code"]).groupby(level=0).sum()


def main():
    w = load_warehouse()
    fs = build_feature_store(w)
    df = country_frame(w, fs)
    df["bottom_up"] = bottom_up_feature(w, fs).reindex(df.index).fillna(0)
    df.to_parquet(REPORTS_DIR / "country_frame.parquet")
    run = wb.init_run("C1-country-forecaster", "experiment", "country-experiments", tags=["regression", "poisson"])
    results = {}
    rkf = list(RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(df))
    feats_td = COUNTRY_FEATURES
    feats_hy = COUNTRY_FEATURES + ["bottom_up"]

    for target in ("Total", "Gold"):
        y = df[target].values.astype(float)
        res = {}

        def cv(make, feats, name):
            X = df[feats].fillna(0).values
            preds = np.zeros((3, len(y)))
            for k, (tr, te) in enumerate(rkf):
                preds[k // 5, te] = make().fit(X[tr], y[tr]).predict(X[te])
            p = np.clip(preds.mean(0), 0, None)
            res[name] = reg_metrics(y, p)
            print(f"  [{target}] {name:30s} MAE={res[name]['mae']:.3f} RMSE={res[name]['rmse']:.3f} "
                  f"rho={res[name]['spearman']:.3f} dev={res[name]['poisson_dev']:.3f}")
            wb.log(run, {f"{target}/{name}/{k}": v for k, v in res[name].items()})
            return p

        # baselines
        ratio = (y.sum() / df["deleg_size"].sum())
        res["baseline_proportional_to_delegation"] = reg_metrics(y, df["deleg_size"].values * ratio)
        print(f"  [{target}] baseline_proportional         MAE={res['baseline_proportional_to_delegation']['mae']:.3f}")
        bu_ratio = y.sum() / df["bottom_up"].sum()
        res["bottom_up_only(scaled)"] = reg_metrics(y, df["bottom_up"].values * bu_ratio)
        print(f"  [{target}] bottom_up_only                MAE={res['bottom_up_only(scaled)']['mae']:.3f}")
        p_glm = cv(poisson_glm, feats_td, "poisson_glm")
        cv(lambda: RandomForestRegressor(500, min_samples_leaf=2, random_state=SEED, n_jobs=-1), feats_td, "random_forest")
        p_lp = cv(lgbm_poisson, feats_td, "lgbm_poisson")
        cv(lgbm_tweedie, feats_td, "lgbm_tweedie")
        p_h = cv(Hurdle, feats_td, "hurdle_lgbm")
        p_glm_h = cv(poisson_glm, feats_hy, "poisson_glm+bottom_up")
        p_lp_h = cv(lgbm_poisson, feats_hy, "lgbm_poisson+bottom_up")
        p_h_h = cv(Hurdle, feats_hy, "hurdle+bottom_up")
        i_d, i_b = feats_hy.index("deleg_size"), feats_hy.index("bottom_up")
        cv(lambda: ScaledExposure(i_d), feats_hy, "scaled_delegation(cv)")
        p_sb = cv(lambda: ScaledExposure(i_b), feats_hy, "scaled_bottom_up(cv)")
        p_ed = cv(lambda: ExposureGBM(i_d), feats_hy, "exposure_gbm[delegation]")
        p_eb = cv(lambda: ExposureGBM(i_b), feats_hy, "exposure_gbm[bottom_up]")
        res["blend(scaled_bu+exposure_bu)"] = reg_metrics(y, (p_sb + p_eb) / 2)
        res["blend(exposure_deleg+exposure_bu)"] = reg_metrics(y, (p_ed + p_eb) / 2)
        res["blend(exposure_bu+lgbm_poisson)"] = reg_metrics(y, (p_eb + p_lp) / 2)
        for k in ("blend(scaled_bu+exposure_bu)", "blend(exposure_deleg+exposure_bu)", "blend(exposure_bu+lgbm_poisson)"):
            print(f"  [{target}] {k:30s} MAE={res[k]['mae']:.3f} RMSE={res[k]['rmse']:.3f} rho={res[k]['spearman']:.3f} dev={res[k]['poisson_dev']:.3f}")
        res["ensemble_topdown(glm+lgbm+hurdle)"] = reg_metrics(y, (p_glm + p_lp + p_h) / 3)
        res["ensemble_hybrid(glm+lgbm+hurdle,+bottom_up)"] = reg_metrics(y, (p_glm_h + p_lp_h + p_h_h) / 3)
        for k in ("ensemble_topdown(glm+lgbm+hurdle)", "ensemble_hybrid(glm+lgbm+hurdle,+bottom_up)"):
            print(f"  [{target}] {k:30s} MAE={res[k]['mae']:.3f} rho={res[k]['spearman']:.3f}")

        # conformal coverage: calibrate on one 5-fold run, evaluate on a disjoint repeat
        splits = rkf[:5]
        mc = MedalCast(feats_hy).fit(df, y, splits)
        cover = {}
        oof2 = np.zeros(len(y))
        for tr, te in rkf[5:10]:
            sub = MedalCast(feats_hy).fit(df.iloc[tr], y[tr], [s for s in
                                                               RepeatedKFold(n_splits=5, n_repeats=1, random_state=1).split(tr)])
            pr = sub.predict(df.iloc[te])
            oof2[te] = pr["pred"].values
            for a in (80, 90):
                inside = (y[te] >= pr[f"lo{a}"].values) & (y[te] <= pr[f"hi{a}"].values)
                cover.setdefault(a, []).extend(inside.tolist())
        res["conformal_coverage"] = {f"{a}%": float(np.mean(v)) for a, v in cover.items()}
        res["conformal_q"] = mc.q_
        print(f"  [{target}] conformal coverage {res['conformal_coverage']}")
        top = df.assign(pred=mc.oof_).sort_values(target, ascending=False).head(15)
        res["top15_oof"] = top[["country", target, "pred", "deleg_size"]].round(1).to_dict("records")
        results[target] = res
        table = pd.DataFrame({k: v for k, v in res.items() if isinstance(v, dict) and "mae" in v}).T
        wb.log_df(run, f"{target}_results", table.reset_index(names="model"))

    OUT.write_text(json.dumps(results, indent=2, default=float))
    wb.finish(run)


if __name__ == "__main__":
    main()
