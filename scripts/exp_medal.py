"""Experiment suite for the athlete-level medal model (M1 / PodiumNet).

Every experiment = one W&B run (group "medal-experiments"); all numbers also land in
artifacts/reports/medal_experiments.json which feeds experiments.md.

    python scripts/exp_medal.py            # all experiments
    python scripts/exp_medal.py zoo hpo    # a subset
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))

from olympics.config import REPORTS_DIR, SEED  # noqa: E402
from olympics.data.loader import load_warehouse  # noqa: E402
from olympics.features.build import NUM_FEATURES, build_feature_store, training_frame  # noqa: E402
from olympics.models.common import binary_metrics, make_pipeline, oof_predict  # noqa: E402
from olympics.models.medal import PodiumNet  # noqa: E402
from olympics.tracking import wandb_utils as wb  # noqa: E402

OUT = REPORTS_DIR / "medal_experiments.json"
RESULTS = json.loads(OUT.read_text()) if OUT.exists() else {}


def save():
    OUT.write_text(json.dumps(RESULTS, indent=2))


def setup():
    w = load_warehouse()
    fs = build_feature_store(w)
    X, y, groups, a = training_frame(w, fs)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr, te = next(outer.split(X, y, groups))
    Xtr, ytr, gtr = X.iloc[tr].reset_index(drop=True), y[tr], groups[tr]
    Xte, yte = X.iloc[te].reset_index(drop=True), y[te]
    cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(Xtr, ytr, gtr))
    return dict(X=X, y=y, groups=groups, a=a, Xtr=Xtr, ytr=ytr, gtr=gtr, Xte=Xte, yte=yte, cv=cv,
                tr_idx=tr, te_idx=te)


def run_cv(name, factory, D, run=None, splits=None):
    t0 = time.time()
    oof = oof_predict(factory, D["Xtr"], D["ytr"], splits or D["cv"])
    m = binary_metrics(D["ytr"], oof)
    m["fit_seconds"] = round(time.time() - t0, 1)
    print(f"  {name:28s} AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} LL={m['log_loss']:.4f} "
          f"Brier={m['brier']:.4f} ({m['fit_seconds']}s)")
    wb.log(run, {f"{name}/{k}": v for k, v in m.items()})
    return m, oof


# ----------------------------------------------------------------------------- experiments
def exp_baselines(D):
    run = wb.init_run("E1-baselines", "experiment", "medal-experiments", tags=["baseline"])
    res = {}
    p = np.full(len(D["ytr"]), D["ytr"].mean())
    res["prior"] = binary_metrics(D["ytr"], p)
    # discipline base rate (fit per fold)
    oof = np.zeros(len(D["ytr"]))
    for tr, te in D["cv"]:
        rates = pd.Series(D["ytr"][tr]).groupby(D["Xtr"]["discipline"].iloc[tr].values).mean()
        oof[te] = D["Xtr"]["discipline"].iloc[te].map(rates).fillna(D["ytr"][tr].mean()).values
    res["discipline_rate"] = binary_metrics(D["ytr"], oof)
    oof = np.zeros(len(D["ytr"]))
    for tr, te in D["cv"]:
        key = D["Xtr"]["country_code"] + "|" + D["Xtr"]["discipline"]
        k = pd.Series(D["ytr"][tr]).groupby(D["Xtr"]["country_code"].iloc[tr].values).agg(["sum", "count"])
        prior = D["ytr"][tr].mean()
        rate = (k["sum"] + 20 * prior) / (k["count"] + 20)
        oof[te] = D["Xtr"]["country_code"].iloc[te].map(rate).fillna(prior).values
        del key
    res["country_rate_smoothed"] = binary_metrics(D["ytr"], oof)
    res["logreg_full"], _ = run_cv("logreg_full", lambda: make_pipeline("logreg"), D, run)
    for k, v in res.items():
        print(f"  {k:28s} AUC={v['roc_auc']:.4f} PR-AUC={v['pr_auc']:.4f}")
    wb.log_df(run, "baselines", pd.DataFrame(res).T.reset_index(names="model"))
    wb.finish(run)
    RESULTS["E1_baselines"] = res


def exp_split_leakage(D):
    """Random stratified CV vs grouped CV: how optimistic is ignoring team structure?"""
    run = wb.init_run("E2-split-leakage", "experiment", "medal-experiments", tags=["validation"])
    rnd = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(D["Xtr"], D["ytr"]))
    res = {}
    res["stratified_random"], _ = run_cv("lgbm_random_cv", lambda: make_pipeline("lightgbm"), D, run, rnd)
    res["stratified_group"], _ = run_cv("lgbm_group_cv", lambda: make_pipeline("lightgbm"), D, run)
    res["optimism_auc"] = res["stratified_random"]["roc_auc"] - res["stratified_group"]["roc_auc"]
    wb.summary(run, {"optimism_auc": res["optimism_auc"]})
    wb.finish(run)
    RESULTS["E2_split_leakage"] = res


def exp_zoo(D):
    run = wb.init_run("E3-model-zoo", "experiment", "medal-experiments", tags=["zoo"])
    res, oofs = {}, {}
    for name in ["logreg", "random_forest", "extra_trees", "hist_gb", "lightgbm", "xgboost", "catboost", "mlp"]:
        res[name], oofs[name] = run_cv(name, lambda n=name: make_pipeline(n), D, run)
    # simple soft-vote of everything
    vote = np.mean(list(oofs.values()), axis=0)
    res["soft_vote_all"] = binary_metrics(D["ytr"], vote)
    corr = pd.DataFrame(oofs).corr(method="spearman").round(3)
    wb.log_df(run, "zoo_results", pd.DataFrame(res).T.reset_index(names="model"))
    wb.log_df(run, "oof_correlation", corr.reset_index(names="model"))
    wb.finish(run)
    RESULTS["E3_zoo"] = res
    RESULTS["E3_oof_spearman"] = corr.to_dict()


def exp_ablation(D):
    run = wb.init_run("E4-feature-ablation", "experiment", "medal-experiments", tags=["ablation"])
    groups = {
        "physical": ["age", "height", "height_missing", "height_z", "age_z", "is_female"],
        "delegation": [c for c in NUM_FEATURES if c.startswith("deleg_")],
        "discipline_structure": ["disc_field_size", "disc_medal_events", "disc_athletes_per_event", "noc_disc_depth"],
        "profile": ["bio_completeness", "has_coach", "n_languages", "foreign_born"],
        "participation": ["n_events", "n_disciplines", "is_team_member", "is_alternate"],
    }
    res = {}
    res["full"], _ = run_cv("full", lambda: make_pipeline("lightgbm"), D, run)
    res["-text"], _ = run_cv("-text", lambda: make_pipeline("lightgbm", text=False), D, run)
    res["-target_encoding"], _ = run_cv("-target_enc", lambda: make_pipeline("lightgbm", target_enc=False), D, run)
    for g, cols in groups.items():
        keep = [c for c in NUM_FEATURES if c not in cols]
        res[f"-{g}"], _ = run_cv(f"-{g}", lambda k=keep: make_pipeline("lightgbm", num_features=k), D, run)
    res["text_only(+cats)"], _ = run_cv("text_only", lambda: make_pipeline("lightgbm", num_features=[],
                                                                           target_enc=False), D, run)
    for dim in (8, 32, 64):
        res[f"svd_dim={dim}"], _ = run_cv(f"svd{dim}", lambda d=dim: make_pipeline("lightgbm", svd_dim=d), D, run)
    for k, v in res.items():
        v["delta_auc_vs_full"] = v["roc_auc"] - res["full"]["roc_auc"]
    wb.log_df(run, "ablation", pd.DataFrame(res).T.reset_index(names="variant"))
    wb.finish(run)
    RESULTS["E4_ablation"] = res


def exp_target_encoding(D):
    """E4b: naive (KFold) vs leakage-aware (GroupKFold) target encoding vs none."""
    run = wb.init_run("E4b-target-encoding", "experiment", "medal-experiments", tags=["leakage", "encoding"])
    res = {}
    for model in ("lightgbm", "logreg", "xgboost"):
        for te in ("naive", False, "group"):
            res[f"{model}|te={te}"], _ = run_cv(f"{model}|te={te}", lambda m=model, t=te: make_pipeline(m, target_enc=t), D, run)
    wb.log_df(run, "target_encoding", pd.DataFrame(res).T.reset_index(names="variant"))
    wb.finish(run)
    RESULTS["E4b_target_encoding"] = res


def exp_hpo(D, n_trials=60):
    """Bayesian HPO (Optuna TPE) of LightGBM; every trial streamed to W&B like a sweep."""
    run = wb.init_run("E5-lightgbm-hpo", "sweep", "medal-experiments", tags=["hpo", "optuna"],
                      config={"n_trials": n_trials, "sampler": "TPE"})
    cv3 = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(D["Xtr"], D["ytr"], D["gtr"]))
    prep_cache = []
    for tr, te in cv3:  # cache preprocessing per fold: HPO only touches the booster
        from olympics.models.common import make_preprocessor
        p = make_preprocessor("tree").fit(D["Xtr"].iloc[tr], D["ytr"][tr])
        prep_cache.append((p.transform(D["Xtr"].iloc[tr]), D["ytr"][tr], p.transform(D["Xtr"].iloc[te]), D["ytr"][te]))

    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 1500, step=100),
            learning_rate=trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            num_leaves=trial.suggest_int("num_leaves", 8, 128, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 100),
            subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        )
        aucs = []
        for Ztr, ytr, Zte, yte in prep_cache:
            m = LGBMClassifier(**params, verbose=-1, random_state=SEED).fit(Ztr, ytr)
            aucs.append(roc_auc_score(yte, m.predict_proba(Zte)[:, 1]))
        auc = float(np.mean(aucs))
        wb.log(run, {"trial": trial.number, "cv_auc": auc, **params})
        return auc

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    best = study.best_params
    print(f"  best 3-fold AUC={study.best_value:.4f} params={best}")
    tuned = {**best, "subsample_freq": 1}
    res = {"best_params": tuned, "best_cv3_auc": study.best_value}
    res["tuned_cv5"], _ = run_cv("lightgbm_tuned", lambda: make_pipeline("lightgbm").set_params(
        **{f"model__{k}": v for k, v in tuned.items()}), D, run)
    hist = study.trials_dataframe()[["number", "value"]]
    res["trajectory_best_so_far"] = hist["value"].cummax().round(4).tolist()
    imp = optuna.importance.get_param_importances(study)
    res["param_importance"] = {k: round(v, 3) for k, v in imp.items()}
    wb.summary(run, {"best_auc": study.best_value, **{f"best/{k}": v for k, v in best.items()}})
    wb.finish(run)
    RESULTS["E5_hpo"] = res


def exp_imbalance(D):
    run = wb.init_run("E6-class-imbalance", "experiment", "medal-experiments", tags=["imbalance"])
    res = {}
    spw = (1 - D["ytr"].mean()) / D["ytr"].mean()
    for label, kw in {"none": {}, "balanced": {"class_weight": "balanced"},
                      "scale_pos_weight=sqrt": {"scale_pos_weight": float(np.sqrt(spw))}}.items():
        res[label], _ = run_cv(f"imb_{label}", lambda k=kw: make_pipeline("lightgbm").set_params(
            **{f"model__{a}": b for a, b in k.items()}), D, run)
    wb.finish(run)
    RESULTS["E6_imbalance"] = res


def exp_ensembles(D):
    """Stacking (PodiumNet) vs voting vs single models, on CV and on the untouched hold-out."""
    from scipy.special import logit
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    run = wb.init_run("E7-ensembles-calibration", "experiment", "medal-experiments", tags=["stacking", "calibration"])
    tuned = RESULTS.get("E5_hpo", {}).get("best_params")
    bases = ["lightgbm", "catboost", "xgboost", "extra_trees", "logreg", "mlp"]
    oofs = {}
    for b in bases:
        f = (lambda b=b: make_pipeline(b).set_params(**{f"model__{k}": v for k, v in tuned.items()})) \
            if (b == "lightgbm" and tuned) else (lambda b=b: make_pipeline(b))
        _, oofs[b] = run_cv(f"base_{b}", f, D, run)
    P = np.column_stack([oofs[b] for b in bases])
    L = logit(np.clip(P, 1e-4, 1 - 1e-4))
    res = {"soft_vote": binary_metrics(D["ytr"], P.mean(1))}
    # level-2 OOF on the OOF matrix (nested) to evaluate stacker honestly
    meta_oof = np.zeros(len(D["ytr"]))
    for tr, te in D["cv"]:
        meta_oof[te] = LogisticRegression().fit(L[tr], D["ytr"][tr]).predict_proba(L[te])[:, 1]
    res["stack_logreg"] = binary_metrics(D["ytr"], meta_oof)
    meta = LogisticRegression().fit(L, D["ytr"])
    res["stack_weights"] = dict(zip(bases, np.round(meta.coef_[0], 3).tolist()))
    # stack subsets
    for subset in [("lightgbm", "catboost"), ("lightgbm", "xgboost", "extra_trees", "logreg"),
                   ("lightgbm", "catboost", "logreg", "mlp"), ("lightgbm", "logreg"), ("lightgbm", "extra_trees")]:
        idx = [bases.index(s) for s in subset]
        mo = np.zeros(len(D["ytr"]))
        for tr, te in D["cv"]:
            mo[te] = LogisticRegression().fit(L[tr][:, idx], D["ytr"][tr]).predict_proba(L[te][:, idx])[:, 1]
        res["stack:" + "+".join(subset)] = binary_metrics(D["ytr"], mo)
    # calibration (nested): none / platt / isotonic on top of the stack
    cal = {"none": meta_oof.copy(), "platt": np.zeros_like(meta_oof), "isotonic": np.zeros_like(meta_oof)}
    for tr, te in D["cv"]:
        cal["platt"][te] = LogisticRegression().fit(logit(np.clip(meta_oof[tr], 1e-4, 1 - 1e-4))[:, None],
                                                    D["ytr"][tr]).predict_proba(
            logit(np.clip(meta_oof[te], 1e-4, 1 - 1e-4))[:, None])[:, 1]
        cal["isotonic"][te] = IsotonicRegression(out_of_bounds="clip").fit(meta_oof[tr], D["ytr"][tr]).predict(meta_oof[te])
    res["calibration"] = {k: binary_metrics(D["ytr"], v) for k, v in cal.items()}
    res["calibration_uncalibrated_lgbm"] = binary_metrics(D["ytr"], oofs["lightgbm"])
    for k, v in res.items():
        if isinstance(v, dict) and "roc_auc" in v:
            print(f"  {k:40s} AUC={v['roc_auc']:.4f} LL={v['log_loss']:.4f} ECE={v['ece']:.4f}")
    wb.finish(run)
    RESULTS["E7_ensembles"] = res


def exp_final_holdout(D):
    """Fit PodiumNet on the 80% train split, score the untouched 20% hold-out + slice analysis."""
    from sklearn.metrics import roc_auc_score
    run = wb.init_run("E8-podiumnet-holdout", "evaluation", "medal-experiments", tags=["final", "holdout"])
    tuned = RESULTS.get("E5_hpo", {}).get("best_params")
    net = PodiumNet(base_params={"lightgbm": tuned} if tuned else None).fit(D["Xtr"], D["ytr"], D["cv"])
    det = net.predict_detailed(D["Xte"])
    p = det["p_medal"].values
    res = {"podiumnet": binary_metrics(D["yte"], p), "bases": net.bases}
    raw = net.meta_.predict_proba(np.log(np.clip(net.oof_base_, 1e-4, 1 - 1e-4) / (1 - np.clip(net.oof_base_, 1e-4, 1 - 1e-4))))[:, 1]
    from sklearn.isotonic import IsotonicRegression
    from olympics.models.medal import _Platt
    for name, cal in {"isotonic": IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999),
                      "platt": _Platt()}.items():
        cal.fit(raw, D["ytr"])
        res[f"podiumnet+{name}"] = binary_metrics(D["yte"], cal.predict(p))
    for b in net.bases:
        res[f"base:{b}"] = binary_metrics(D["yte"], det[f"p_{b}"].values)
    # threshold selection on train OOF, applied to hold-out
    from sklearn.metrics import f1_score, precision_recall_curve
    pr, rc, th = precision_recall_curve(D["ytr"], net.oof_)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-9, None)
    t_best = float(th[np.nanargmax(f1[:-1])])
    res["threshold_f1_opt"] = t_best
    res["holdout_f1_at_opt"] = float(f1_score(D["yte"], p >= t_best))
    res["holdout_f1_at_0.5"] = float(f1_score(D["yte"], p >= 0.5))
    # top-k precision: of the 100 most likely medallists, how many medalled?
    order = np.argsort(-p)
    res["precision_at_100"] = float(D["yte"][order[:100]].mean())
    res["precision_at_500"] = float(D["yte"][order[:500]].mean())
    # slices
    ate = D["a"].iloc[D["te_idx"]].reset_index(drop=True)
    slices = {}
    for col in ["gender", "continent"]:
        for val, idx in ate.groupby(col).groups.items():
            yy = D["yte"][idx]
            if yy.min() != yy.max() and len(idx) > 50:
                slices[f"{col}={val}"] = {"n": len(idx), "auc": float(roc_auc_score(yy, p[idx])),
                                          "base_rate": float(yy.mean()), "mean_pred": float(p[idx].mean())}
    for val in (0, 1):
        idx = np.where(D["Xte"]["is_team_member"].values == val)[0]
        yy = D["yte"][idx]
        slices[f"team_member={val}"] = {"n": len(idx), "auc": float(roc_auc_score(yy, p[idx])),
                                        "base_rate": float(yy.mean()), "mean_pred": float(p[idx].mean())}
    res["slices"] = slices
    # reliability curve
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
    res["reliability"] = [{"bin": f"{bins[i]:.1f}-{bins[i+1]:.1f}", "n": int((idx == i).sum()),
                           "pred": float(p[idx == i].mean()) if (idx == i).any() else None,
                           "obs": float(D["yte"][idx == i].mean()) if (idx == i).any() else None} for i in range(10)]
    print(json.dumps({k: v for k, v in res.items() if k not in ("slices", "reliability")}, indent=1)[:2500])
    wb.summary(run, {f"holdout/{k}": v for k, v in res["podiumnet"].items()})
    wb.log_df(run, "slices", pd.DataFrame(slices).T.reset_index(names="slice"))
    wb.finish(run)
    RESULTS["E8_holdout"] = res


def exp_shap(D):
    import shap
    run = wb.init_run("E9-shap-global", "analysis", "medal-experiments", tags=["explainability"])
    tuned = RESULTS.get("E5_hpo", {}).get("best_params") or {}
    pipe = make_pipeline("lightgbm").set_params(**{f"model__{k}": v for k, v in tuned.items()})
    pipe.fit(D["Xtr"], D["ytr"])
    Z = pipe.named_steps["prep"].transform(D["Xte"])
    names = pipe.named_steps["prep"].get_feature_names_out()
    sv = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(Z)
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False)
    RESULTS["E9_shap_top20"] = imp.head(20).round(4).to_dict()
    print(imp.head(20).round(4).to_string())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from olympics.config import FIGURES_DIR
        shap.summary_plot(sv, Z, feature_names=list(names), show=False, max_display=20)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "shap_summary_medal.png", dpi=130)
        plt.close()
        if run is not None:
            import wandb
            run.log({"shap_summary": wandb.Image(str(FIGURES_DIR / "shap_summary_medal.png"))})
    except Exception as exc:
        print("shap plot skipped:", exc)
    wb.finish(run)


EXPERIMENTS = {"baselines": exp_baselines, "leakage": exp_split_leakage, "zoo": exp_zoo,
               "ablation": exp_ablation, "target_encoding": exp_target_encoding, "hpo": exp_hpo, "imbalance": exp_imbalance,
               "ensembles": exp_ensembles, "holdout": exp_final_holdout, "shap": exp_shap}

if __name__ == "__main__":
    D = setup()
    print(f"train={len(D['ytr'])} holdout={len(D['yte'])} pos_rate={D['ytr'].mean():.3f}")
    for key in (sys.argv[1:] or EXPERIMENTS):
        print(f"\n=== {key} ===")
        EXPERIMENTS[key](D)
        save()
