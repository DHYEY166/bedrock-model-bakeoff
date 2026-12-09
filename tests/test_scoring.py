import pytest

from bakeoff.pricing import NO_PRICE
from bakeoff.scoring import percentile, summarize, verdict


def rows_for(model, matches, latency, tokens=(1000, 100), label="a"):
    out = []
    for i, m in enumerate(matches):
        out.append({"model_id": model, "case_id": str(i), "label": label, "answer": label if m else "b",
                    "match": int(m), "json_valid_first": 1, "repair_retry": 0,
                    "input_tokens": tokens[0], "output_tokens": tokens[1], "true_cost_usd": "",
                    "latency_ms": latency, "error": ""})
    return out


PRICES = {"cheap": {"input": 0.1, "output": 0.4}, "pricey": {"input": 1.0, "output": 4.0}}


def test_percentile_nearest_rank():
    assert percentile([5, 1, 3, 2, 4], 50) == 3
    assert percentile(list(range(1, 101)), 95) == 95
    assert percentile([], 50) is None


def test_full_weights_when_all_prices_known():
    rows = rows_for("cheap", [1, 1, 0, 0], 1000) + rows_for("pricey", [1, 1, 1, 1], 500)
    summary, notes, used = summarize(rows, prices=PRICES)
    assert used == {"correctness": 0.6, "cost": 0.2, "latency": 0.2}
    assert notes == []
    by = {s["model_id"]: s for s in summary}
    # pricey: 0.6*1 + 0.2*(cheap cost / pricey cost = 0.1) + 0.2*1
    assert by["pricey"]["composite"] == pytest.approx(0.6 + 0.2 * 0.1 + 0.2, abs=1e-4)
    assert by["cheap"]["composite"] == pytest.approx(0.6 * 0.5 + 0.2 + 0.2 * 0.5, abs=1e-4)


def test_missing_price_drops_cost_term_and_renormalizes():
    rows = rows_for("cheap", [1, 0], 1000) + rows_for("unknown", [1, 1], 1000)
    summary, notes, used = summarize(rows, prices=PRICES)
    assert used["cost"] == 0.0
    assert used["correctness"] == pytest.approx(0.75)
    assert used["latency"] == pytest.approx(0.25)
    by = {s["model_id"]: s for s in summary}
    assert by["unknown"]["true_cost_usd"] == NO_PRICE
    assert by["unknown"]["cost_per_1k_cases_usd"] == NO_PRICE
    assert by["unknown"]["composite"] == pytest.approx(1.0)
    assert by["cheap"]["composite"] == pytest.approx(0.75 * 0.5 + 0.25)
    assert "unknown" in notes[0]


def test_price_added_later_is_used_by_score_only():
    rows = rows_for("later", [1], 1000)
    s1, _, used1 = summarize(rows, prices={})
    assert used1["cost"] == 0.0
    s2, _, _ = summarize(rows, prices={"later": {"input": 1.0, "output": 1.0}})
    assert s2[0]["true_cost_usd"] == pytest.approx(0.0011)


def test_no_labels_drops_correctness():
    rows = rows_for("cheap", [0, 0], 1000, label="")
    summary, notes, used = summarize(rows, prices=PRICES)
    assert used["correctness"] == 0.0
    assert summary[0]["accuracy"] == ""
    assert "no labels" in notes[0]


def test_judge_as_correctness_source():
    rows = rows_for("cheap", [1, 1], 1000) + rows_for("pricey", [1, 1], 1000)
    judge_rows = [{"model_id": "cheap", "judge_score": 4}, {"model_id": "pricey", "judge_score": 10}]
    summary, _, _ = summarize(rows, judge_rows, PRICES, correctness="judge")
    by = {s["model_id"]: s for s in summary}
    assert by["pricey"]["judge_avg_0_10"] == 10
    assert by["cheap"]["composite"] == pytest.approx(0.6 * 0.4 + 0.2 + 0.2)


def test_retries_count_toward_cost_and_failed_calls_excluded_from_latency():
    rows = rows_for("cheap", [1, 1], 1000)
    rows[1].update({"repair_retry": 1, "input_tokens": 2000, "output_tokens": 200})
    rows.append({**rows[0], "case_id": "x", "error": "call error: Throttling", "latency_ms": "", "match": 0,
                 "answer": "INVALID", "input_tokens": 0, "output_tokens": 0})
    s = summarize(rows, prices=PRICES)[0][0]
    assert s["repair_retries"] == 1 and s["failed_calls"] == 1
    assert s["true_cost_usd"] == pytest.approx((3000 * 0.1 + 300 * 0.4) / 1e6, abs=1e-9)
    assert s["latency_p50_ms"] == 1000


def test_verdict_names_the_winner_and_flags_mock():
    rows = rows_for("cheap", [1, 1], 1000) + rows_for("pricey", [0, 0], 1000)
    summary, _, _ = summarize(rows, prices=PRICES)
    assert verdict(summary).startswith("Ship: cheap")
    assert verdict(summary, mock=True).startswith("MOCK: Ship: cheap")
