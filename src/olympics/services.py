"""Inference service layer shared by the Gradio UI, the REST API and the MCP server.

All models are loaded lazily once; every public predict_* call is timed and logged
through the InferenceMonitor (JSONL + W&B).
"""
from __future__ import annotations

import json
import os
from functools import cached_property

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from olympics.config import MODELS_DIR
from olympics.data.geo import noc_to_continent
from olympics.data.loader import BIO_FIELDS, load_warehouse
from olympics.features.build import FeatureStore, athlete_features
from olympics.monitoring.logger import InferenceMonitor, Timer

PRETTY = {
    "deleg_size": "delegation size", "deleg_log_size": "delegation size (log)", "te_country_code": "country strength",
    "te_discipline": "discipline medal rate", "noc_disc_depth": "teammates from same country in sport",
    "disc_athletes_per_event": "competitors per medal event", "n_events": "number of events entered",
    "is_team_member": "team-event athlete", "height_z": "height vs sport norm", "age_z": "age vs sport norm",
    "bio_completeness": "profile completeness", "deleg_n_coaches": "coaches in delegation",
    "deleg_n_officials": "officials from country", "deleg_n_disciplines": "sports covered by delegation",
    "deleg_female_share": "delegation female share", "deleg_team_share": "delegation team share",
    "deleg_mean_bio": "delegation profile richness", "disc_field_size": "athletes in discipline",
    "disc_medal_events": "medal events in discipline", "has_coach": "named coach", "is_female": "female",
    "n_languages": "languages spoken", "foreign_born": "born abroad", "height_missing": "height not reported",
}


def pretty(name: str) -> str:
    if name.startswith("truncatedsvd"):
        return f"bio text topic #{name[12:]}"
    if name.startswith("discipline_"):
        return f"sport = {name[11:]}"
    if name.startswith("continent_"):
        return f"continent = {name[10:]}"
    return PRETTY.get(name, name.replace("_", " "))


class Services:
    def __init__(self, monitor: bool = True):
        self.w = load_warehouse()
        self.monitor = InferenceMonitor(wandb_enabled=monitor and os.getenv("DISABLE_WANDB") != "1")

    # ---------------------------------------------------------------- lazy artifacts
    @cached_property
    def fs(self):
        return FeatureStore.load()

    @cached_property
    def podiumnet(self):
        return joblib.load(MODELS_DIR / "podiumnet.joblib")

    @cached_property
    def medalcast(self):
        return joblib.load(MODELS_DIR / "medalcast.joblib")

    @cached_property
    def sportmatch(self):
        return joblib.load(MODELS_DIR / "sportmatch.joblib")

    @cached_property
    def archetypes(self):
        return pd.read_parquet(MODELS_DIR / "archetypes.parquet")

    @cached_property
    def athlete_scores(self):
        return pd.read_parquet(MODELS_DIR / "athlete_scores.parquet")

    @cached_property
    def country_scores(self):
        return pd.read_parquet(MODELS_DIR / "country_scores.parquet")

    @cached_property
    def model_card(self):
        return json.loads((MODELS_DIR / "model_card.json").read_text())

    @cached_property
    def _bio_index(self):
        a = self.w.athletes
        docs = a[BIO_FIELDS].fillna("").astype(str).agg(" ".join, axis=1) + " " + a["discipline"] + " " + a["country"]
        vec = TfidfVectorizer(stop_words="english", min_df=2, ngram_range=(1, 2), sublinear_tf=True)
        return vec, vec.fit_transform(docs)

    # ---------------------------------------------------------------- M1
    def _athlete_row(self, gender, age, height, discipline, country_code, n_events=1, is_team_member=False,
                     has_coach=True, bio_completeness=0.4, bio_text="", n_languages=1):
        row = {"gender": gender, "age": float(age), "height": float(height) if height else np.nan,
               "discipline": discipline, "country_code": country_code, "n_events": int(n_events),
               "n_disciplines": 1, "is_team_member": int(bool(is_team_member)), "has_coach": int(bool(has_coach)),
               "bio_completeness": float(bio_completeness), "n_languages": int(n_languages), "foreign_born": 0,
               "hobbies": bio_text or None}
        return pd.DataFrame([row])

    def predict_medal(self, gender: str, age: float, height: float | None, discipline: str, country_code: str,
                      n_events: int = 1, is_team_member: bool = False, has_coach: bool = True,
                      bio_completeness: float = 0.4, bio_text: str = "", log: bool = True) -> dict:
        with Timer() as t:
            X = athlete_features(self._athlete_row(gender, age, height, discipline, country_code, n_events,
                                                   is_team_member, has_coach, bio_completeness, bio_text), self.fs)
            det = self.podiumnet.predict_detailed(X).iloc[0]
            shap = self.podiumnet.explain(X, top=10)
        p = float(det["p_medal"])
        out = {"p_medal": p, "agreement": float(det["agreement"]),
               "base": {k[2:]: float(v) for k, v in det.items() if k.startswith("p_") and k != "p_medal"},
               "shap": [{"feature": pretty(r.feature), "raw": r.feature, "value": float(r.value), "shap": float(r.shap)}
                        for r in shap.itertuples()],
               "shap_base_value": shap.attrs.get("base_value", 0.0),
               "discipline_base_rate": float(self.w.athletes.loc[self.w.athletes.discipline == discipline,
                                                                  "is_medallist"].mean())}
        if log:
            out["request_id"] = self.monitor.log(
                "medal", {"gender": gender, "age": age, "height": height if height else None, "discipline": discipline,
                          "country_code": country_code, "n_events": n_events, "deleg_size":
                          float(X["deleg_size"].iloc[0]) if X["deleg_size"].notna().iloc[0] else None,
                          "bio_completeness": bio_completeness},
                {"p_medal": p, "agreement": out["agreement"]}, t.ms)
        out["latency_ms"] = t.ms
        return out

    def predict_medal_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        need = {"gender", "age", "discipline", "country_code"}
        missing = need - set(df.columns)
        if missing:
            raise ValueError(f"CSV is missing columns: {sorted(missing)}")
        df = df.copy()
        df["height"] = df["height"] if "height" in df else np.nan
        with Timer() as t:
            X = athlete_features(df, self.fs)
            det = self.podiumnet.predict_detailed(X)
        self.monitor.log("medal_batch", {"rows": len(df)}, {"mean_p": float(det.p_medal.mean())}, t.ms)
        return pd.concat([df.reset_index(drop=True), det.reset_index(drop=True).round(4)], axis=1)

    def sensitivity(self, base: dict, param: str, grid) -> pd.DataFrame:
        """Vectorised what-if curve: one batched forward pass over the whole grid."""
        rows = pd.concat([self._athlete_row(**{**base, param: v}) for v in grid], ignore_index=True)
        p = self.podiumnet.predict_proba(athlete_features(rows, self.fs))
        return pd.DataFrame({param: grid, "p_medal": p})

    # ---------------------------------------------------------------- M2
    def forecast_country(self, country_code: str, deleg_multiplier: float = 1.0, coaches_multiplier: float = 1.0,
                         log: bool = True) -> dict:
        cs = self.country_scores
        if country_code not in cs.index:
            raise ValueError(f"unknown NOC {country_code}")
        with Timer() as t:
            row = cs.loc[[country_code]].copy()
            row["deleg_size"] *= deleg_multiplier
            row["deleg_log_size"] = np.log1p(row["deleg_size"])
            row["bottom_up"] *= deleg_multiplier
            row["deleg_n_coaches"] *= coaches_multiplier
            res = {}
            for target, mc in self.medalcast["models"].items():
                p = mc.predict(row).iloc[0]
                res[target] = {k: float(v) for k, v in p.items()}
                res[target]["actual"] = int(row[target].iloc[0])
        if log:
            res["request_id"] = self.monitor.log("country", {"country_code": country_code, "deleg_multiplier": deleg_multiplier,
                                                             "coaches_multiplier": coaches_multiplier},
                                                 {"total_pred": res["Total"]["pred"], "gold_pred": res["Gold"]["pred"]}, t.ms)
        res["latency_ms"] = t.ms
        return res

    # ---------------------------------------------------------------- M3
    def match_sport(self, height: float, age: float, gender: str, country_code: str | None = None, log: bool = True):
        continent = noc_to_continent(country_code) if country_code else "Europe"
        with Timer() as t:
            rec = self.sportmatch.recommend(height, age, gender == "Female", continent, k=5)
            twins = self.sportmatch.twins(height, age, gender == "Female", n=8)
        if log:
            self.monitor.log("sport", {"height": height, "age": age, "gender": gender},
                             {"top1": rec.discipline.iloc[0], "top1_p": float(rec.probability.iloc[0])}, t.ms)
        return rec, twins

    # ---------------------------------------------------------------- search
    def search_bios(self, query: str, k: int = 10) -> pd.DataFrame:
        if not query or not query.strip():
            return pd.DataFrame()
        vec, M = self._bio_index
        sims = linear_kernel(vec.transform([query]), M).ravel()
        idx = np.argsort(-sims)[:k]
        a = self.w.athletes.iloc[idx]
        out = a[["name", "country", "discipline", "best_medal"]].copy()
        snippet_cols = ["hero", "hobbies", "philosophy", "reason", "occupation"]
        out["matched_text"] = a[snippet_cols].apply(
            lambda r: " | ".join(str(v) for v in r if isinstance(v, str) and v.strip()), axis=1).str[:180]
        out["score"] = np.round(sims[idx], 3)
        return out[out.score > 0]
