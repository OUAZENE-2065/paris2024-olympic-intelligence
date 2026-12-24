"""Unit + integration tests:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from olympics.config import DATA_RAW, MODELS_DIR  # noqa: E402
from olympics.data import geo  # noqa: E402
from olympics.data.loader import parse_list  # noqa: E402
from olympics.models.common import GroupTargetEncoder, binary_metrics, expected_calibration_error  # noqa: E402
from olympics.monitoring.logger import build_reference, psi  # noqa: E402

needs_data = pytest.mark.skipif(not (DATA_RAW / "athletes.csv").exists(), reason="dataset not downloaded")
needs_models = pytest.mark.skipif(not (MODELS_DIR / "podiumnet.joblib").exists(), reason="models not trained")


# ----------------------------------------------------------------------------- pure units
@pytest.mark.parametrize("raw,expected", [
    ("['Judo']", ["Judo"]), ("[Athletics]", ["Athletics"]), ("[Men's 4 x 400m Relay]", ["Men's 4 x 400m Relay"]),
    (None, []), ("", []), ("['a', 'b']", ["a", "b"]),
])
def test_parse_list_handles_malformed(raw, expected):
    assert parse_list(raw) == expected


def test_geo_mappings():
    assert geo.noc_to_iso3("GER") == "DEU"
    assert geo.noc_to_iso3("USA") == "USA"
    assert geo.noc_to_continent("KEN") == "Africa"
    assert geo.noc_to_continent("EOR") == "Refugee Team"
    assert geo.canonical_venue("La Concorde 3") == "La Concorde"
    assert geo.canonical_venue("Grand Palais - Red Piste") == "Grand Palais"
    assert geo.venue_coords("Stade de France")[0] == pytest.approx(48.92, abs=0.05)


def test_group_target_encoder_never_sees_own_group():
    # every member of a group has the same label; a leaky encoder would reproduce it exactly
    X = pd.DataFrame({"country_code": list("AABBCCDDEEFF") * 10, "discipline": ["x"] * 120})
    y = np.array([1, 1, 0, 0] * 30)
    y = np.where(X.country_code.isin(list("ACE")), 1, 0)
    enc = GroupTargetEncoder(group_cols=("country_code", "discipline"), smoothing=0.0, n_splits=3)
    Z = enc.fit_transform(X, y)
    own = pd.Series(y).groupby(X.country_code).mean()
    leak = X.country_code.map(own).values
    assert not np.allclose(Z[:, 0], leak), "encoding equals the row's own-group label rate: leakage"
    # inference-time transform uses all data
    assert np.allclose(enc.transform(X)[:, 0], leak)


def test_psi_properties():
    rng = np.random.default_rng(0)
    ref = build_reference(pd.DataFrame({"x": rng.normal(size=5000)}), ["x"])["x"]
    same = psi(ref["edges"], ref["frac"], rng.normal(size=5000))
    shifted = psi(ref["edges"], ref["frac"], rng.normal(1.5, 1, size=5000))
    assert same < 0.05 < 0.25 < shifted


def test_metrics_sane():
    y = np.array([0, 0, 1, 1])
    m = binary_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["roc_auc"] == 1.0 and m["brier"] < 0.05
    assert expected_calibration_error(y, np.array([0, 0, 1, 1.0])) == 0


# ----------------------------------------------------------------------------- data + features
@needs_data
def test_warehouse_integrity():
    from olympics.data.loader import load_warehouse
    w = load_warehouse()
    a = w.athletes
    assert len(a) == a.code.nunique() > 10_000
    assert a.height.min() > 100 or a.height.isna().all()  # zeros were converted to NaN
    assert set(a.is_medallist.unique()) <= {0, 1}
    # known source quirk: medals.csv has one more INA medal than medals_total.csv
    diff = w.medals.groupby("country_code").size() - w.medals_total.set_index("country_code").Total
    assert diff[diff != 0].to_dict() == {"INA": 1}
    assert w.venues.lat.notna().all()


@needs_data
def test_features_no_target_columns():
    from olympics.data.loader import load_warehouse
    from olympics.features.build import build_feature_store, training_frame
    w = load_warehouse()
    X, y, groups, _ = training_frame(w, build_feature_store(w))
    banned = {"is_medallist", "n_medals", "n_gold", "best_medal", "Gold", "Total"}
    assert not banned & set(X.columns)
    assert len(X) == len(y) == len(groups)


# ----------------------------------------------------------------------------- models / services
@needs_models
def test_services_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("DISABLE_WANDB", "1")
    from olympics.services import Services
    s = Services(monitor=False)
    out = s.predict_medal("Female", 22, 175, "Swimming", "USA", 3, True, True, 0.6, log=False)
    assert 0 <= out["p_medal"] <= 1 and len(out["shap"]) == 10
    strong = s.predict_medal("Male", 26, None, "Rowing", "GBR", 1, True, log=False)["p_medal"]
    weak = s.predict_medal("Male", 26, None, "Rowing", "TGA", 1, False, log=False)["p_medal"]
    assert strong > weak
    fc = s.forecast_country("USA", log=False)
    assert fc["Total"]["lo90"] <= fc["Total"]["pred"] <= fc["Total"]["hi90"]
    bigger = s.forecast_country("USA", 1.5, log=False)["Total"]["pred"]
    assert bigger > fc["Total"]["pred"]
    rec, twins = s.match_sport(205, 25, "Male", "USA", log=False)
    assert rec.probability.is_monotonic_decreasing and len(twins) == 8
    assert not s.search_bios("Usain Bolt").empty
