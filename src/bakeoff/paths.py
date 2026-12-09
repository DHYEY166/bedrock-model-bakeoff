"""Locations of the bundled example task and price file."""
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_PRICES = DATA_DIR / "prices.json"
EXAMPLE_TASK = DATA_DIR / "disputes" / "task.json"
