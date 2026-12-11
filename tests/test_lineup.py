import json

from bakeoff.paths import DEFAULT_PRICES
from bakeoff.pricing import load_prices

# Verified on 2026-12-11 against the AWS Price List bulk file for Amazon Bedrock (us-east-1,
# Standard on-demand, USD per 1M tokens) and the model cards in the Bedrock user guide.
DEFAULT = {
    "us.amazon.ergo-1.0": (1.10, 3.30),
    "us.amazon.nova-2-lite-v1:0": (0.33, 2.75),
    "openai.gpt-oss-120b-1:0": (0.15, 0.60),
    "openai.gpt-oss-20b-1:0": (0.07, 0.30),
    "mistral.mistral-large-3-675b-instruct": (0.50, 1.50),
    "qwen.qwen3-32b-v1:0": (0.15, 0.60),
    "deepseek.v3.2": (0.62, 1.85),
}
EXTRAS = {
    "us.amazon.nova-pro-v1:0": (0.80, 3.20),
    "us.meta.llama4-maverick-17b-instruct-v1:0": (0.24, 0.97),
}


def test_default_lineup_ids_and_prices():
    data = load_prices()
    assert set(data["contenders"]) == set(DEFAULT) and len(data["contenders"]) == 7
    for mid, (i, o) in DEFAULT.items():
        assert data["models"][mid]["input"] == i and data["models"][mid]["output"] == o


def test_extras_are_priced_but_not_default():
    data = load_prices()
    assert set(data["extras"]) == set(EXTRAS)
    for mid, (i, o) in EXTRAS.items():
        assert data["models"][mid]["input"] == i and data["models"][mid]["output"] == o
        assert mid not in data["contenders"]


def test_every_listed_model_names_its_sources():
    data = json.loads(DEFAULT_PRICES.read_text())
    for mid in list(DEFAULT) + list(EXTRAS):
        m = data["models"][mid]
        assert m["name"] and m["provider"]
        assert m["model_card"].startswith("https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-")
        assert m["price_rows"]["input"] and m["price_rows"]["output"]


def test_no_anthropic_model_in_the_lineup():
    data = load_prices()
    for mid in data["contenders"] + data["extras"]:
        assert "anthropic" not in mid


def test_price_source_is_stated():
    data = json.loads(DEFAULT_PRICES.read_text())
    assert "pricing.us-east-1.amazonaws.com" in data["source"] and data["retrieved_at"] == "2026-12-11"
