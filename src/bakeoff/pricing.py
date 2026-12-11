"""Prices per 1M tokens, read from a JSON file. Prices are never guessed.

A model ID that is not in the file has no price. Its cost shows as NO_PRICE and
the cost term is left out of the composite score (see scoring.py).
"""
import json
from pathlib import Path

from bakeoff.paths import DEFAULT_PRICES

NO_PRICE = "n/a (add to prices.json)"


def load_prices(path=None):
    """Return the whole price file as a dict. Prices are under the "models" key."""
    path = Path(path) if path else DEFAULT_PRICES
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    models = data.get("models", {})
    for mid, p in models.items():
        if not isinstance(p, dict) or "input" not in p or "output" not in p:
            raise ValueError(f"{path}: price for {mid} needs 'input' and 'output' (USD per 1M tokens)")
    data.setdefault("contenders", [])
    data.setdefault("extras", [])
    return data


def cost_usd(prices, model_id, input_tokens, output_tokens):
    """USD cost, or None when the model has no price in the file."""
    p = prices.get(model_id)
    if not p:
        return None
    return (input_tokens * float(p["input"]) + output_tokens * float(p["output"])) / 1_000_000
