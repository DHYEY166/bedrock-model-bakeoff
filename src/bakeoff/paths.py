"""Locations of the bundled example task, example results and price file."""
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_PRICES = DATA_DIR / "prices.json"
EXAMPLE_TASK = DATA_DIR / "disputes" / "task.json"          # the original 40 cases
FULL_TASK = DATA_DIR / "disputes" / "task_full.json"        # 40 original + 34 holdout cases (74)
EXAMPLE_RESULTS = DATA_DIR / "example_results"              # a mock run, for the UI demo and screenshots
