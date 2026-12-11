import pytest

from bakeoff.cli import main
from bakeoff.estimate import Assumptions, estimate_run, format_estimate
from bakeoff.paths import FULL_TASK
from bakeoff.pricing import load_prices
from bakeoff.task import load_task


@pytest.fixture(scope="module")
def full():
    return load_task(config=FULL_TASK)


def test_one_model_arithmetic(full):
    a = Assumptions(chars_per_token=4.0, output_tokens=(100, 200, 400), retry_rate=(0.0, 0.1, 0.2))
    prices = {"m.one": {"input": 1.0, "output": 2.0}}
    est = estimate_run(full, ["m.one"], prices, assumptions=a)
    m = est["models"][0]
    assert m["calls"] == 74 and m["priced"]
    in_tok = m["input_tokens_per_call"]
    expected = 74 * (in_tok * 1.0 + 200 * 2.0) / 1e6 * 1.1
    assert m["cost_expected"] == pytest.approx(expected, rel=1e-6)
    assert m["cost_low"] < m["cost_expected"] < m["cost_high"]
    assert est["total"]["expected"] == pytest.approx(m["cost_expected"])


def test_unpriced_model_is_listed_not_counted(full):
    prices = {"m.one": {"input": 1.0, "output": 2.0}}
    est = estimate_run(full, ["m.one", "m.none"], prices)
    assert est["unpriced"] == ["m.none"]
    assert est["total"]["expected"] == pytest.approx(est["models"][0]["cost_expected"])


def test_judge_adds_cost_and_uses_its_own_price(full):
    prices = {"m.one": {"input": 1.0, "output": 2.0}, "j.judge": {"input": 0.5, "output": 1.0}}
    base = estimate_run(full, ["m.one", "m.one2"], prices)
    with_judge = estimate_run(full, ["m.one", "m.one2"], prices, judge=True, judge_model="j.judge")
    assert with_judge["judge"]["calls"] == 74
    assert with_judge["judge"]["cost_expected"] > 0
    assert with_judge["total"]["expected"] == pytest.approx(base["total"]["expected"] + with_judge["judge"]["cost_expected"])
    assert base["judge"] is None


def test_limit_and_per_split_change_the_call_count(full):
    prices = {"m.one": {"input": 1.0, "output": 2.0}}
    assert estimate_run(full, ["m.one"], prices, limit=10)["models"][0]["calls"] == 10
    assert estimate_run(full, ["m.one"], prices, per_split=5)["models"][0]["calls"] == 10


def test_default_lineup_with_judge_stays_under_five_dollars(full):
    price_file = load_prices()
    est = estimate_run(full, price_file["contenders"], price_file["models"], judge=True)
    assert not est["unpriced"]
    assert 0 < est["total"]["low"] < est["total"]["expected"] < est["total"]["high"] < 5.0
    text = format_estimate(est)
    assert "low" in text and "expected" in text and "high" in text and "assumption" in text.lower()


def test_cli_estimate_needs_no_credentials(capsys, monkeypatch):
    for k in ("AWS_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert main(["--estimate", "--judge"]) == 0
    out = capsys.readouterr().out
    assert "74" in out and "expected" in out and "us.amazon.ergo-1.0" in out


def test_cli_max_cost_refuses_when_the_high_estimate_is_above(capsys):
    assert main(["--estimate", "--judge", "--max-cost", "0.01"]) == 1
    assert "max-cost" in capsys.readouterr().out
    assert main(["--estimate", "--judge", "--max-cost", "50"]) == 0
