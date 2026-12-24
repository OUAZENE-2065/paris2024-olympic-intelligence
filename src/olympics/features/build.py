"""Feature engineering + a tiny "feature store".

Only *pre-competition* information is used (no results, no medal tallies) so the
models answer "given what was known at the opening ceremony, who medals?".

The feature store (NOC stats + discipline stats) is persisted so the Gradio app
computes features for a hypothetical athlete exactly like the training pipeline.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from olympics.config import MODELS_DIR
from olympics.data.loader import BIO_FIELDS, Warehouse

CAT_FEATURES = ["discipline", "continent", "country_code"]
NUM_FEATURES = [
    "is_female", "age", "height", "height_missing", "height_z", "age_z",
    "n_events", "n_disciplines", "is_team_member", "is_alternate", "has_coach",
    "bio_completeness", "foreign_born", "n_languages",
    "deleg_size", "deleg_log_size", "deleg_n_disciplines", "deleg_female_share",
    "deleg_n_coaches", "deleg_n_officials", "deleg_team_share", "deleg_mean_bio",
    "noc_disc_depth", "disc_field_size", "disc_medal_events", "disc_athletes_per_event",
]
TEXT_FEATURE = "bio_text"
TARGET = "is_medallist"


def _n_languages(s) -> int:
    return 0 if not isinstance(s, str) else len([x for x in s.replace(";", ",").split(",") if x.strip()])


@dataclass
class FeatureStore:
    noc: pd.DataFrame          # index: country_code
    discipline: pd.DataFrame   # index: discipline
    disc_gender: pd.DataFrame  # index: (discipline, is_female) -> height/age mean+std
    noc_disc: pd.DataFrame     # index: (country_code, discipline) -> depth

    def save(self, path=MODELS_DIR / "feature_store"):
        path.mkdir(parents=True, exist_ok=True)
        self.noc.to_parquet(path / "noc.parquet")
        self.discipline.to_parquet(path / "discipline.parquet")
        self.disc_gender.reset_index().to_parquet(path / "disc_gender.parquet")
        self.noc_disc.reset_index().to_parquet(path / "noc_disc.parquet")

    @classmethod
    def load(cls, path=MODELS_DIR / "feature_store"):
        return cls(
            pd.read_parquet(path / "noc.parquet"),
            pd.read_parquet(path / "discipline.parquet"),
            pd.read_parquet(path / "disc_gender.parquet").set_index(["discipline", "is_female"]),
            pd.read_parquet(path / "noc_disc.parquet").set_index(["country_code", "discipline"]),
        )


def build_feature_store(w: Warehouse) -> FeatureStore:
    a = w.athletes.assign(is_female=(w.athletes.gender == "Female").astype(int))
    noc = a.groupby("country_code").agg(
        deleg_size=("code", "size"),
        deleg_n_disciplines=("discipline", "nunique"),
        deleg_female_share=("is_female", "mean"),
        deleg_team_share=("is_team_member", "mean"),
        deleg_mean_bio=("bio_completeness", "mean"),
        continent=("continent", "first"),
        country=("country", "first"),
    )
    noc["deleg_log_size"] = np.log1p(noc["deleg_size"])
    noc["deleg_n_coaches"] = w.coaches.groupby("country_code").size().reindex(noc.index).fillna(0)
    noc["deleg_n_officials"] = w.officials.groupby("organisation_code").size().reindex(noc.index).fillna(0)

    medal_events = w.schedules[w.schedules.event_medal == 1].groupby("discipline")["event"].nunique()
    disc = a.groupby("discipline").agg(disc_field_size=("code", "size"))
    disc["disc_medal_events"] = medal_events.reindex(disc.index).fillna(1).clip(lower=1)
    disc["disc_athletes_per_event"] = disc["disc_field_size"] / disc["disc_medal_events"]

    dg = a.groupby(["discipline", "is_female"]).agg(
        h_mean=("height", "mean"), h_std=("height", "std"), a_mean=("age", "mean"), a_std=("age", "std")
    )
    nd = a.groupby(["country_code", "discipline"]).size().rename("noc_disc_depth").to_frame()
    return FeatureStore(noc, disc, dg, nd)


def athlete_features(df: pd.DataFrame, fs: FeatureStore) -> pd.DataFrame:
    """df needs: gender, age, height, discipline, country_code (+ optional bio columns)."""
    X = pd.DataFrame(index=df.index)
    X["discipline"] = df["discipline"].astype(str)
    X["country_code"] = df["country_code"].astype(str)
    X["is_female"] = (df["gender"] == "Female").astype(int)
    X["age"] = df["age"].astype(float)
    X["height"] = df["height"].astype(float)
    X["height_missing"] = X["height"].isna().astype(int)
    key = list(zip(X["discipline"], X["is_female"]))
    dg = fs.disc_gender.reindex(key)
    X["height_z"] = ((X["height"].values - dg["h_mean"].values) / dg["h_std"].replace(0, np.nan).values)
    X["age_z"] = ((X["age"].values - dg["a_mean"].values) / dg["a_std"].replace(0, np.nan).values)
    get = lambda c, d=0: df[c] if c in df else d  # noqa: E731
    X["n_events"] = get("n_events", 1)
    X["n_disciplines"] = get("n_disciplines", 1)
    X["is_team_member"] = get("is_team_member", 0)
    X["is_alternate"] = (get("function", "Athlete") == "Alternate Athlete").astype(int) if "function" in df else 0
    X["has_coach"] = df["coach"].notna().astype(int) if "coach" in df else get("has_coach", 0)
    X["bio_completeness"] = get("bio_completeness", 0.3)
    if "birth_country" in df and "country" in df:
        X["foreign_born"] = (df["birth_country"].notna() & (df["birth_country"] != df["country"])).astype(int)
    else:
        X["foreign_born"] = get("foreign_born", 0)
    X["n_languages"] = df["lang"].map(_n_languages) if "lang" in df else get("n_languages", 1)

    noc = fs.noc.reindex(X["country_code"])
    X["continent"] = noc["continent"].fillna("Other").values
    for c in ["deleg_size", "deleg_log_size", "deleg_n_disciplines", "deleg_female_share",
              "deleg_n_coaches", "deleg_n_officials", "deleg_team_share", "deleg_mean_bio"]:
        X[c] = noc[c].values
    X["noc_disc_depth"] = fs.noc_disc.reindex(list(zip(X["country_code"], X["discipline"])))["noc_disc_depth"].fillna(1).values
    d = fs.discipline.reindex(X["discipline"])
    for c in ["disc_field_size", "disc_medal_events", "disc_athletes_per_event"]:
        X[c] = d[c].values
    X[TEXT_FEATURE] = _bio_text(df)
    return X


def _bio_text(df: pd.DataFrame) -> pd.Series:
    cols = [c for c in BIO_FIELDS if c in df]
    if not cols:
        return pd.Series([""] * len(df), index=df.index)
    return df[cols].fillna("").astype(str).agg(" ".join, axis=1).str.lower()


def training_frame(w: Warehouse, fs: FeatureStore):
    a = w.athletes.copy()
    X = athlete_features(a, fs)
    y = a[TARGET].values
    # Group = NOC x discipline so teammates never straddle train/test (they share the label).
    groups = (a["country_code"] + "|" + a["discipline"]).values
    return X, y, groups, a


# ----------------------------------------------------------------------------- NOC level
COUNTRY_FEATURES = [
    "deleg_size", "deleg_log_size", "deleg_n_disciplines", "deleg_female_share", "deleg_n_coaches",
    "deleg_n_officials", "deleg_team_share", "deleg_mean_bio", "mean_age", "mean_height_z",
    "share_with_coach", "share_multi_event", "team_disciplines",
]


def country_frame(w: Warehouse, fs: FeatureStore) -> pd.DataFrame:
    X, _, _, a = training_frame(w, fs)
    agg = X.assign(country_code=a["country_code"].values).groupby("country_code").agg(
        mean_age=("age", "mean"), mean_height_z=("height_z", "mean"), share_with_coach=("has_coach", "mean"),
        share_multi_event=("n_events", lambda s: (s > 1).mean()),
    )
    team_disc = a[a.is_team_member == 1].groupby("country_code")["discipline"].nunique()
    df = fs.noc.join(agg)
    df["team_disciplines"] = team_disc.reindex(df.index).fillna(0)
    tot = w.medals_total.set_index("country_code")
    for c in ("Gold", "Silver", "Bronze", "Total"):
        df[c] = tot[c].reindex(df.index).fillna(0).astype(int)
    df["mean_height_z"] = df["mean_height_z"].fillna(0)
    return df


def save_meta(meta: dict, name: str):
    (MODELS_DIR / f"{name}.json").write_text(json.dumps(meta, indent=2, default=str))
