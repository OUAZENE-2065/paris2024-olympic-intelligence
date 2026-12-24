"""Raw CSV -> clean, typed, enriched tables (cached as parquet).

All downstream code (analytics, features, models, app) consumes `load_warehouse()`.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from olympics.config import DATA_PROCESSED, DATA_RAW, GAMES_START
from olympics.data import geo

BIO_FIELDS = [
    "nickname", "hobbies", "occupation", "education", "family", "lang", "coach",
    "reason", "hero", "influence", "philosophy", "sporting_relatives", "ritual", "other_sports",
]
MEDAL_SHORT = {"Gold Medal": "Gold", "Silver Medal": "Silver", "Bronze Medal": "Bronze"}


def parse_list(value) -> list[str]:
    """Parse "['a', 'b']" and the malformed "[a, b]" variants found in the dataset."""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        out = ast.literal_eval(value)
        return [str(x) for x in out] if isinstance(out, (list, tuple)) else [str(out)]
    except (ValueError, SyntaxError):
        return [x.strip(" '\"") for x in value.strip("[]").split(",") if x.strip(" '\"")]


def _clean_html(s):
    return s.replace("<br>", " ").replace("<br/>", " ") if isinstance(s, str) else s


@dataclass
class Warehouse:
    athletes: pd.DataFrame
    medallists: pd.DataFrame
    medals: pd.DataFrame
    medals_total: pd.DataFrame
    nocs: pd.DataFrame
    schedules: pd.DataFrame
    venues: pd.DataFrame
    events: pd.DataFrame
    teams: pd.DataFrame
    coaches: pd.DataFrame
    officials: pd.DataFrame
    torch: pd.DataFrame


def _athletes(raw: pd.DataFrame, medallists: pd.DataFrame) -> pd.DataFrame:
    a = raw.copy()
    a["height"] = a["height"].where(a["height"] > 0)
    a["weight"] = a["weight"].where(a["weight"] > 0)
    a["birth_date"] = pd.to_datetime(a["birth_date"], errors="coerce")
    a["age"] = ((pd.Timestamp(GAMES_START) - a["birth_date"]).dt.days / 365.25).round(2)
    a["disciplines_list"] = a["disciplines"].map(parse_list)
    a["events_list"] = a["events"].map(parse_list)
    a["discipline"] = a["disciplines_list"].str[0].fillna("Unknown")
    a["n_disciplines"] = a["disciplines_list"].str.len()
    a["n_events"] = a["events_list"].str.len()
    a["continent"] = a["country_code"].map(geo.noc_to_continent)
    a["iso3"] = a["country_code"].map(geo.noc_to_iso3)
    for f in BIO_FIELDS:
        a[f] = a[f].map(_clean_html)
    a["bio_completeness"] = a[BIO_FIELDS].notna().sum(axis=1) / len(BIO_FIELDS)

    med = medallists[medallists["is_medallist"]].copy()
    med["medal"] = med["medal_type"].map(MEDAL_SHORT)
    counts = med.pivot_table(index="code_athlete", columns="medal", values="event", aggfunc="count", fill_value=0)
    counts = counts.reindex(columns=["Gold", "Silver", "Bronze"], fill_value=0)
    counts.columns = ["n_gold", "n_silver", "n_bronze"]
    a = a.merge(counts, left_on="code", right_index=True, how="left")
    for c in ("n_gold", "n_silver", "n_bronze"):
        a[c] = a[c].fillna(0).astype(int)
    a["n_medals"] = a[["n_gold", "n_silver", "n_bronze"]].sum(axis=1)
    a["is_medallist"] = (a["n_medals"] > 0).astype(int)
    a["best_medal"] = np.select(
        [a.n_gold > 0, a.n_silver > 0, a.n_bronze > 0], ["Gold", "Silver", "Bronze"], default="None"
    )
    return a


def build_warehouse() -> Warehouse:
    r = lambda name: pd.read_csv(DATA_RAW / f"{name}.csv")  # noqa: E731
    medallists = r("medallists")
    athletes = _athletes(r("athletes"), medallists)

    medallists["medal"] = medallists["medal_type"].map(MEDAL_SHORT)
    medallists["continent"] = medallists["country_code"].map(geo.noc_to_continent)
    medallists["medal_date"] = pd.to_datetime(medallists["medal_date"])

    medals = r("medals")
    medals["medal"] = medals["medal_type"].map(MEDAL_SHORT)
    medals["continent"] = medals["country_code"].map(geo.noc_to_continent)
    medals["iso3"] = medals["country_code"].map(geo.noc_to_iso3)
    medals["medal_date"] = pd.to_datetime(medals["medal_date"])

    mt = r("medals_total").rename(columns={"Gold Medal": "Gold", "Silver Medal": "Silver", "Bronze Medal": "Bronze"})
    mt["continent"] = mt["country_code"].map(geo.noc_to_continent)
    mt["iso3"] = mt["country_code"].map(geo.noc_to_iso3)

    nocs = r("nocs")
    nocs["continent"] = nocs["code"].map(geo.noc_to_continent)
    nocs["iso3"] = nocs["code"].map(geo.noc_to_iso3)

    s = r("schedules")
    s["start"] = pd.to_datetime(s["start_date"], utc=True).dt.tz_convert("Europe/Paris").dt.tz_localize(None)
    s["end"] = pd.to_datetime(s["end_date"], utc=True).dt.tz_convert("Europe/Paris").dt.tz_localize(None)
    s["day"] = pd.to_datetime(s["day"])
    coords = s["venue"].map(geo.venue_coords)
    s["lat"] = coords.map(lambda c: c[0] if c else np.nan)
    s["lon"] = coords.map(lambda c: c[1] if c else np.nan)

    v = r("venues")
    v["sports_list"] = v["sports"].map(parse_list)
    vc = v["venue"].map(geo.venue_coords)
    v["lat"] = vc.map(lambda c: c[0] if c else np.nan)
    v["lon"] = vc.map(lambda c: c[1] if c else np.nan)
    v["city"] = vc.map(lambda c: c[2] if c else None)
    v["date_start"] = pd.to_datetime(v["date_start"], utc=True).dt.tz_localize(None)
    v["date_end"] = pd.to_datetime(v["date_end"], utc=True).dt.tz_localize(None)
    s["venue_canonical"] = s["venue"].map(geo.canonical_venue)
    v["n_sessions"] = v["venue"].map(s["venue_canonical"].value_counts()).fillna(0).astype(int)

    teams = r("teams")
    teams["athletes_list"] = teams["athletes"].map(parse_list)
    team_members = {int(c) for codes in teams["athletes_codes"].map(parse_list) for c in codes if c.isdigit()}
    athletes["is_team_member"] = athletes["code"].isin(team_members).astype(int)
    coaches = r("coaches")
    officials = r("technical_officials")
    officials["disciplines_list"] = officials["disciplines"].map(parse_list)
    torch = r("torch_route")
    return Warehouse(athletes, medallists, medals, mt, nocs, s, v, r("events"), teams, coaches, officials, torch)


_TABLES = list(Warehouse.__dataclass_fields__)


def save_warehouse(w: Warehouse) -> None:
    for name in _TABLES:
        df = getattr(w, name).copy()
        for c in df.columns:  # lists -> parquet-friendly
            if df[c].map(lambda x: isinstance(x, list)).any():
                df[c] = df[c].map(lambda x: list(x) if isinstance(x, list) else [])
        df.to_parquet(DATA_PROCESSED / f"{name}.parquet", index=False)


@lru_cache(maxsize=1)
def load_warehouse(rebuild: bool = False) -> Warehouse:
    if not rebuild and all((DATA_PROCESSED / f"{n}.parquet").exists() for n in _TABLES):
        tables = {n: pd.read_parquet(DATA_PROCESSED / f"{n}.parquet") for n in _TABLES}
        for df in tables.values():  # parquet returns numpy arrays for list columns
            for c in df.columns:
                if c.endswith("_list"):
                    df[c] = df[c].map(lambda x: list(x) if x is not None else [])
        return Warehouse(**tables)
    w = build_warehouse()
    save_warehouse(w)
    return w


if __name__ == "__main__":
    w = load_warehouse(rebuild=True)
    for n in _TABLES:
        print(f"{n:14s} {getattr(w, n).shape}")
