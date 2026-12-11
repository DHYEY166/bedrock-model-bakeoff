"""The trade-off chart must render for close costs (linear axis) and wide costs (log axis)."""
from bakeoff.ui import charts


def _board(costs):
    return [{"name": f"m{i}", "accuracy": 0.6 + i / 20, "cost_per_1k": c, "p50": 1000 + i,
             "p95": 2000, "is_winner": i == 0} for i, c in enumerate(costs)]


def test_tradeoff_chart_with_close_costs_has_valid_spec():
    chart = charts.tradeoff_chart(_board([0.20, 0.25, 0.30]))
    spec = chart.to_dict()
    assert spec["layer"]


def test_tradeoff_chart_with_wide_costs_has_valid_spec():
    chart = charts.tradeoff_chart(_board([0.05, 0.50, 2.00]))
    spec = chart.to_dict()
    assert spec["layer"]
