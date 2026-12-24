"""Hugging Face Spaces / local entry point:  python app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from olympics.ui.app import launch  # noqa: E402

if __name__ == "__main__":
    launch()
