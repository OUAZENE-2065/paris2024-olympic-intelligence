"""Central configuration: paths, environment and global constants."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
for _k in ("WANDB_MODE", "WANDB_ENTITY", "WANDB_API_KEY"):  # empty values confuse wandb
    if not os.environ.get(_k, "x").strip():
        os.environ.pop(_k)

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS / "models"
REPORTS_DIR = ARTIFACTS / "reports"
FIGURES_DIR = ARTIFACTS / "figures"
LOGS_DIR = ROOT / "logs"

for _d in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

KAGGLE_DATASET = "piterfm/paris-2024-olympic-summer-games"

# Opening ceremony: reference date for athlete ages.
GAMES_START = "2024-07-26"
SEED = 42

WANDB_PROJECT = os.getenv("WANDB_PROJECT", "paris2024-olympics")
WANDB_ENTITY = os.getenv("WANDB_ENTITY") or None


def wandb_mode() -> str:
    """online if a key is present (or forced), otherwise offline (runs sync later)."""
    forced = (os.getenv("WANDB_MODE") or "").strip().lower()
    if forced in {"online", "offline", "disabled"}:
        return forced
    return "online" if os.getenv("WANDB_API_KEY") else "offline"


MEDAL_COLORS = {"Gold": "#D4AF37", "Silver": "#A8A9AD", "Bronze": "#CD7F32"}
