"""Download the Paris 2024 dataset from Kaggle (token read from .env)."""
from __future__ import annotations

import os
import subprocess
import sys

from olympics.config import DATA_RAW, KAGGLE_DATASET


def download(force: bool = False) -> None:
    if (DATA_RAW / "athletes.csv").exists() and not force:
        print(f"[download] dataset already present in {DATA_RAW}")
        return
    if not os.getenv("KAGGLE_API_TOKEN") and not os.getenv("KAGGLE_KEY"):
        sys.exit("KAGGLE_API_TOKEN missing: add it to .env")
    cmd = ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(DATA_RAW), "--unzip"]
    print("[download]", " ".join(cmd))
    subprocess.run(cmd, check=True, env=os.environ.copy())


if __name__ == "__main__":
    download(force="--force" in sys.argv)
