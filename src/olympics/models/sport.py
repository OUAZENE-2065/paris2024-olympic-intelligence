"""M3 SportMatch (which discipline fits your body?) and M4 discipline archetype clustering."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from olympics.config import SEED
from olympics.data.loader import Warehouse

SPORT_NUM = ["height", "age", "is_female"]
SPORT_CAT = ["continent"]
MIN_ATHLETES = 40


def sport_frame(w: Warehouse) -> pd.DataFrame:
    a = w.athletes
    a = a[a["height"].notna() & a["age"].notna()].copy()
    counts = a["discipline"].value_counts()
    a = a[a["discipline"].isin(counts[counts >= MIN_ATHLETES].index)]
    a["is_female"] = (a["gender"] == "Female").astype(int)
    return a.reset_index(drop=True)


def sport_preprocessor(with_context: bool = True):
    parts = [("num", StandardScaler(), SPORT_NUM)]
    if with_context:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), SPORT_CAT))
    return ColumnTransformer(parts)


class SportMatch:
    """Calibrated multiclass discipline recommender + 'athlete twin' retrieval."""

    def __init__(self, estimator, with_context: bool = True):
        self.pipe = Pipeline([("prep", sport_preprocessor(with_context)), ("model", estimator)])

    def fit(self, df: pd.DataFrame):
        self.pipe.fit(df[SPORT_NUM + SPORT_CAT], df["discipline"])
        self.classes_ = self.pipe.classes_
        self.prior_ = df["discipline"].value_counts(normalize=True)
        self.ref_ = df[["name", "country_code", "discipline", "height", "age", "is_female", "best_medal"]].reset_index(drop=True)
        self.scaler_ = StandardScaler().fit(df[SPORT_NUM])
        self.nn_ = NearestNeighbors(n_neighbors=8).fit(self.scaler_.transform(df[SPORT_NUM]) * [1, 0.6, 5])
        return self

    def recommend(self, height, age, is_female, continent, k=5) -> pd.DataFrame:
        q = pd.DataFrame([{"height": height, "age": age, "is_female": int(is_female), "continent": continent}])
        p = self.pipe.predict_proba(q)[0]
        out = pd.DataFrame({"discipline": self.classes_, "probability": p})
        out["lift_vs_prior"] = out["probability"] / out["discipline"].map(self.prior_)
        return out.sort_values("probability", ascending=False).head(k).reset_index(drop=True)

    def twins(self, height, age, is_female, n=6) -> pd.DataFrame:
        q = self.scaler_.transform(pd.DataFrame([[height, age, int(is_female)]], columns=SPORT_NUM)) * [1, 0.6, 5]
        dist, idx = self.nn_.kneighbors(q, n_neighbors=n)
        out = self.ref_.iloc[idx[0]].copy()
        out["similarity"] = np.round(1 / (1 + dist[0]), 3)
        return out


# ----------------------------------------------------------------------------- clustering
def discipline_profiles(w: Warehouse) -> pd.DataFrame:
    a = w.athletes.assign(is_female=(w.athletes.gender == "Female").astype(int))
    prof = a.groupby("discipline").agg(
        n_athletes=("code", "size"), mean_age=("age", "mean"), age_spread=("age", "std"),
        female_share=("is_female", "mean"), team_share=("is_team_member", "mean"),
        events_per_athlete=("n_events", "mean"), n_countries=("country_code", "nunique"),
        bio_completeness=("bio_completeness", "mean"), medal_rate=("is_medallist", "mean"),
    )
    med_age = a[a.is_medallist == 1].groupby("discipline")["age"].mean()
    prof["medallist_age_gap"] = (med_age - prof["mean_age"]).reindex(prof.index).fillna(0)
    m = w.medals.groupby(["discipline", "country_code"]).size()
    share = m / m.groupby(level=0).transform("sum")
    prof["medal_hhi"] = (share ** 2).groupby(level=0).sum().reindex(prof.index).fillna(1)
    prof["medal_countries"] = m.groupby(level=0).size().reindex(prof.index).fillna(0)
    deleg = a.groupby("country_code").size()
    prof["participant_deleg_size"] = a.assign(d=a.country_code.map(deleg)).groupby("discipline")["d"].mean()
    prof["log_n_athletes"] = np.log(prof["n_athletes"])
    return prof


CLUSTER_FEATURES = ["mean_age", "age_spread", "female_share", "team_share", "events_per_athlete",
                    "log_n_athletes", "medal_rate", "medallist_age_gap", "medal_hhi",
                    "participant_deleg_size", "bio_completeness"]


def describe_cluster(center: pd.Series) -> str:
    """Turn a standardized centroid into a human-readable archetype name."""
    traits = []
    rules = [("team_share", "Team", "Individual"), ("mean_age", "Veteran", "Youthful"),
             ("medal_hhi", "Dominated", "Open"), ("log_n_athletes", "Mass-field", "Niche"),
             ("events_per_athlete", "Multi-event", None), ("female_share", "Female-leaning", None)]
    for col, hi, lo in rules:
        if center[col] > 0.6 and hi:
            traits.append(hi)
        elif center[col] < -0.6 and lo:
            traits.append(lo)
    return " · ".join(traits[:3]) or "Balanced"


def fit_archetypes(prof: pd.DataFrame, k: int = 5):
    sc = StandardScaler().fit(prof[CLUSTER_FEATURES])
    Z = sc.transform(prof[CLUSTER_FEATURES])
    km = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(Z)
    pca = PCA(n_components=2, random_state=SEED).fit(Z)
    coords = pca.transform(Z)
    centers = pd.DataFrame(km.cluster_centers_, columns=CLUSTER_FEATURES)
    names = {i: describe_cluster(centers.loc[i]) for i in range(k)}
    seen = {}
    for i, n in names.items():  # disambiguate duplicate names
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[i] = f"{n} ({seen[n]})"
    out = prof.copy()
    out["cluster"] = km.labels_
    out["archetype"] = out["cluster"].map(names)
    out["pc1"], out["pc2"] = coords[:, 0], coords[:, 1]
    return out, {"scaler": sc, "kmeans": km, "pca": pca, "names": names,
                 "explained_variance": pca.explained_variance_ratio_.tolist()}
