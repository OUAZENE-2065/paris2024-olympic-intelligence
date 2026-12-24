"""Production training pipeline: data -> features -> 4 models -> artifacts -> W&B registry.

    python scripts/train.py            # full pipeline (≈ 5-8 min on a laptop CPU)

Produces artifacts/models/*:
    podiumnet.joblib       M1 stacked + calibrated athlete medal model
    medalcast.joblib       M2 country medal forecaster (+ conformal band)
    sportmatch.joblib      M3 discipline recommender + athlete-twin index
    archetypes.joblib      M4 discipline clustering
    feature_store/         NOC & discipline lookup tables used at inference time
    reference.json         training distributions for drift monitoring (PSI)
    athlete_scores.parquet OOF medal probabilities for every athlete (surprise index)
    country_scores.parquet OOF + full-fit forecasts for every NOC
    model_card.json        metrics, data version, hyper-parameters
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from olympics.config import DATA_PROCESSED, DATA_RAW, MODELS_DIR, REPORTS_DIR, SEED  # noqa: E402
from olympics.data.loader import load_warehouse  # noqa: E402
from olympics.features.build import (COUNTRY_FEATURES, build_feature_store, country_frame,  # noqa: E402
                                     training_frame)
from olympics.models.common import binary_metrics, make_pipeline, oof_predict  # noqa: E402
from olympics.models.country import MedalCast  # noqa: E402
from olympics.models.medal import PodiumNet  # noqa: E402
from olympics.models.sport import SportMatch, discipline_profiles, fit_archetypes, sport_frame  # noqa: E402
from olympics.monitoring.logger import build_reference  # noqa: E402
from olympics.tracking import wandb_utils as wb  # noqa: E402


def data_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(DATA_RAW.glob("*.csv")):
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def tuned_lgbm_params():
    p = REPORTS_DIR / "medal_experiments.json"
    if p.exists():
        return json.loads(p.read_text()).get("E5_hpo", {}).get("best_params")
    return None


def main():
    t0 = time.time()
    card = {"data_version": data_hash(), "trained_at": pd.Timestamp.now("UTC").isoformat()}

    # ---------------------------------------------------------------- data + dataset artifact
    run = wb.init_run("dataset-v1", "dataset", "pipeline", tags=["data"])
    w = load_warehouse(rebuild=True)
    fs = build_feature_store(w)
    fs.save()
    wb.log_artifact(run, DATA_RAW, "paris2024-raw", "dataset", metadata={"sha": card["data_version"],
                                                                         "source": "kaggle:piterfm/paris-2024-olympic-summer-games"})
    wb.log_artifact(run, DATA_PROCESSED, "paris2024-warehouse", "dataset",
                    metadata={"tables": {n: list(getattr(w, n).shape) for n in w.__dataclass_fields__}})
    wb.finish(run)

    # ---------------------------------------------------------------- M1 PodiumNet
    print("[M1] PodiumNet ...")
    X, y, groups, a = training_frame(w, fs)
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, groups))
    tuned = tuned_lgbm_params()
    run = wb.init_run("podiumnet-train", "train", "pipeline", tags=["M1", "stacking"],
                      config={"bases": ["lightgbm", "xgboost", "extra_trees", "logreg"], "lgbm": tuned})
    net = PodiumNet(bases=("lightgbm", "xgboost", "extra_trees", "logreg"),
                    base_params={"lightgbm": tuned} if tuned else None).fit(X, y, splits)
    m1 = binary_metrics(y, net.oof_)
    m1["stack_weights"] = dict(zip(net.bases, np.round(net.meta_.coef_[0], 3).tolist()))
    print("     OOF", {k: round(v, 4) for k, v in m1.items() if isinstance(v, float)})
    wb.summary(run, {f"oof/{k}": v for k, v in m1.items() if isinstance(v, float)})
    joblib.dump(net, MODELS_DIR / "podiumnet.joblib", compress=3)
    wb.log_artifact(run, MODELS_DIR / "podiumnet.joblib", "podiumnet", "model", aliases=("latest", "production"),
                    metadata=m1, registry="PodiumNet")
    wb.finish(run)
    card["PodiumNet"] = m1

    scores = a[["code", "name", "country_code", "country", "discipline", "gender", "age", "height",
                "is_medallist", "best_medal", "n_medals"]].copy()
    scores["p_medal_oof"] = net.oof_
    scores["surprise"] = scores["is_medallist"] - scores["p_medal_oof"]
    scores.to_parquet(MODELS_DIR / "athlete_scores.parquet", index=False)

    # ---------------------------------------------------------------- M2 MedalCast
    print("[M2] MedalCast ...")
    cdf = country_frame(w, fs)
    blind = oof_predict(lambda: make_pipeline("lightgbm", target_enc=False), X, y,
                        list(GroupKFold(5).split(X, y, a["country_code"])))
    cdf["bottom_up"] = pd.Series(blind, index=a["country_code"]).groupby(level=0).sum().reindex(cdf.index).fillna(0)
    feats = COUNTRY_FEATURES + ["bottom_up"]
    run = wb.init_run("medalcast-train", "train", "pipeline", tags=["M2", "poisson", "conformal"])
    cards = {}
    models = {}
    for target in ("Total", "Gold"):
        ks = list(KFold(5, shuffle=True, random_state=SEED).split(cdf))
        mc = MedalCast(feats).fit(cdf, cdf[target].values, ks)
        models[target] = mc
        cdf[f"{target}_oof"] = mc.oof_
        pred = mc.predict(cdf)
        for c in pred.columns:
            cdf[f"{target}_{c}"] = pred[c].values
        mae = float(np.mean(np.abs(cdf[target] - mc.oof_)))
        cards[target] = {"oof_mae": mae, "conformal_q": mc.q_}
        print(f"     {target}: OOF MAE={mae:.3f}")
    joblib.dump({"models": models, "features": feats}, MODELS_DIR / "medalcast.joblib", compress=3)
    cdf.to_parquet(MODELS_DIR / "country_scores.parquet")
    wb.summary(run, {f"{t}/oof_mae": v["oof_mae"] for t, v in cards.items()})
    wb.log_artifact(run, MODELS_DIR / "medalcast.joblib", "medalcast", "model", aliases=("latest", "production"),
                    metadata=cards, registry="MedalCast")
    wb.finish(run)
    card["MedalCast"] = cards

    # ---------------------------------------------------------------- M3 SportMatch + M4 archetypes
    print("[M3] SportMatch / [M4] archetypes ...")
    run = wb.init_run("sportmatch-archetypes-train", "train", "pipeline", tags=["M3", "M4"])
    sdf = sport_frame(w)
    sm = SportMatch(LogisticRegression(max_iter=3000, class_weight="balanced")).fit(sdf)
    joblib.dump(sm, MODELS_DIR / "sportmatch.joblib", compress=3)
    prof, arch = fit_archetypes(discipline_profiles(w), k=5)
    prof.to_parquet(MODELS_DIR / "archetypes.parquet")
    joblib.dump(arch, MODELS_DIR / "archetypes.joblib")
    wb.log_df(run, "archetypes", prof.reset_index()[["discipline", "archetype", "pc1", "pc2"]])
    wb.log_artifact(run, MODELS_DIR / "sportmatch.joblib", "sportmatch", "model", registry="SportMatch")
    wb.log_artifact(run, MODELS_DIR / "archetypes.joblib", "archetypes", "model")
    wb.finish(run)
    card["SportMatch"] = {"classes": list(sm.classes_), "n_train": len(sdf)}
    card["Archetypes"] = {"k": 5, "names": arch["names"], "pca_explained_variance": arch["explained_variance"]}

    # ---------------------------------------------------------------- monitoring reference
    ref_df = X.assign(p_medal=net.oof_)
    ref = build_reference(ref_df, ["age", "height", "n_events", "deleg_size", "bio_completeness", "p_medal"])
    (MODELS_DIR / "reference.json").write_text(json.dumps(ref, indent=2))
    card["train_seconds"] = round(time.time() - t0, 1)
    (MODELS_DIR / "model_card.json").write_text(json.dumps(card, indent=2, default=str))
    print(f"done in {card['train_seconds']}s")


if __name__ == "__main__":
    main()
