"""The pure helpers behind the interactive results view. No Streamlit here."""
import shutil
from collections import Counter
from pathlib import Path

import pytest

from bakeoff import explore, scoring
from bakeoff import results as R

FIXTURE = Path(__file__).parent / "fixtures" / "full_run_74"
QWEN = "qwen.qwen3-32b-v1:0"
GPT120 = "openai.gpt-oss-120b-1:0"
ERGO = "us.amazon.ergo-1.0"


@pytest.fixture
def res(tmp_path):
    d = tmp_path / "full-run"
    shutil.copytree(FIXTURE, d)
    return R.load_results(d)


# ---------------------------------------------------------------- what-if scoring
def test_run_settings_come_from_run_json(res):
    s = explore.run_settings(res)
    assert s["weights"] == {"correctness": 0.6, "cost": 0.2, "latency": 0.2}
    assert s["min_accuracy"] == pytest.approx(0.90)
    assert s["correctness"] == "accuracy"


def test_what_if_with_run_settings_keeps_the_saved_ranking(res):
    s = explore.run_settings(res)
    view = explore.what_if(res, s["weights"], s["min_accuracy"], s["correctness"])
    assert [x["model_id"] for x in view.summary] == [x["model_id"] for x in res.summary]
    saved = {x["model_id"]: x["composite"] for x in res.summary}
    for x in view.summary:
        assert x["composite"] == pytest.approx(saved[x["model_id"]], abs=1e-3)


def test_what_if_uses_the_same_scoring_code_as_the_cli(res):
    weights = {"correctness": 0.3, "cost": 0.5, "latency": 0.2}
    view = explore.what_if(res, weights, 0.5, "accuracy")
    cli, _, _ = scoring.summarize(res.rows, res.judge_rows, R._price_models(), "accuracy", weights, 0.5)
    assert [x["model_id"] for x in view.summary] == [x["model_id"] for x in cli]
    for a, b in zip(view.summary, cli):
        assert a["composite"] == pytest.approx(float(b["composite"]))


def test_what_if_does_not_change_the_loaded_results(res):
    before = [dict(x) for x in res.summary]
    explore.what_if(res, {"correctness": 1, "cost": 0, "latency": 0}, 0.0, "accuracy")
    assert res.summary == before and res.min_accuracy == pytest.approx(0.90)


def test_lowering_the_floor_lets_the_cheap_model_win(res):
    view = explore.what_if(res, None, 0.0, None)
    assert view.min_accuracy == 0.0
    assert R.leaderboard(view)[0]["model_id"] == QWEN
    assert R.verdict_text(view).startswith("Ship: " + QWEN)


def test_correctness_only_picks_the_most_accurate_model(res):
    view = explore.what_if(res, {"correctness": 1.0, "cost": 0.0, "latency": 0.0}, 0.0, "accuracy")
    best = max(res.summary, key=lambda s: s["accuracy"])["model_id"]
    assert R.leaderboard(view)[0]["model_id"] == best


def test_judge_correctness_is_used_when_asked(res):
    view = explore.what_if(res, {"correctness": 1.0, "cost": 0.0, "latency": 0.0}, 0.0, "judge")
    best = max(res.summary, key=lambda s: s["judge_avg_0_10"])["model_id"]
    assert R.leaderboard(view)[0]["model_id"] == best


def test_is_run_settings(res):
    s = explore.run_settings(res)
    assert explore.is_run_settings(res, s["weights"], s["min_accuracy"], s["correctness"])
    assert not explore.is_run_settings(res, s["weights"], 0.5, s["correctness"])
    assert not explore.is_run_settings(res, {"correctness": 1, "cost": 0, "latency": 0}, 0.9, "accuracy")


def test_all_zero_weights_are_refused(res):
    with pytest.raises(ValueError):
        explore.what_if(res, {"correctness": 0, "cost": 0, "latency": 0}, 0.9, "accuracy")


# ---------------------------------------------------------------- model details
def test_model_detail_has_splits_mistakes_and_slow_and_costly_cases(res):
    d = explore.model_detail(res, QWEN, top=5)
    rows = [r for r in res.rows if r["model_id"] == QWEN]
    assert d["model_id"] == QWEN and d["cases"] == len(rows)
    assert set(d["splits"]) == {"original", "holdout"}
    want = Counter((r["label"], r["answer"]) for r in rows if r["label"] != r["answer"])
    assert {(m["label"], m["answer"]): m["count"] for m in d["mistakes"]} == dict(want)
    lat = sorted(rows, key=lambda r: -float(r["latency_ms"]))[:5]
    assert [x["case_id"] for x in d["slowest"]] == [r["case_id"] for r in lat]
    assert len(d["costliest"]) == 5
    costs = [x["cost_usd"] for x in d["costliest"]]
    assert costs == sorted(costs, reverse=True)


# ---------------------------------------------------------------- mistakes grid
def test_confusion_counts_every_label_and_answer_pair(res):
    grid = explore.confusion(res)
    assert sum(c["count"] for c in grid) == len(res.rows)
    for c in grid:
        assert c["correct"] == (c["label"] == c["answer"])


def test_confusion_for_one_model(res):
    grid = explore.confusion(res, GPT120)
    assert sum(c["count"] for c in grid) == sum(1 for r in res.rows if r["model_id"] == GPT120)


def test_cases_in_a_cell_match_the_rows(res):
    top = max((c for c in explore.confusion(res) if not c["correct"]), key=lambda c: c["count"])
    ids = explore.cases_in_cell(res, top["label"], top["answer"])
    want = sorted({r["case_id"] for r in res.rows if r["label"] == top["label"] and r["answer"] == top["answer"]})
    assert ids == want
    one = explore.cases_in_cell(res, top["label"], top["answer"], QWEN)
    assert set(one) <= set(ids)


# ---------------------------------------------------------------- head to head
def test_head_to_head_counts(res):
    h = explore.head_to_head(res, GPT120, QWEN)
    a = {r["case_id"]: r for r in res.rows if r["model_id"] == GPT120}
    b = {r["case_id"]: r for r in res.rows if r["model_id"] == QWEN}
    common = sorted(set(a) & set(b))
    agree = sum(1 for c in common if a[c]["answer"] == b[c]["answer"])
    assert h["cases"] == len(common) and h["agree"] == agree
    assert h["agreement"] == pytest.approx(agree / len(common))
    assert len(h["disagreements"]) == len(common) - agree
    assert h["only_a"] == sum(1 for c in common if a[c]["match"] == "1" and b[c]["match"] == "0")
    assert h["only_b"] == sum(1 for c in common if a[c]["match"] == "0" and b[c]["match"] == "1")
    for d in h["disagreements"]:
        right = {"a": a[d["case_id"]]["answer"] == d["label"], "b": b[d["case_id"]]["answer"] == d["label"]}
        assert d["right"] == ("a" if right["a"] else "b" if right["b"] else "neither")


def test_head_to_head_with_the_same_model_twice_agrees_on_everything(res):
    h = explore.head_to_head(res, ERGO, ERGO)
    assert h["agreement"] == 1.0 and h["disagreements"] == []


def test_reply_reason_reads_the_reason_field():
    assert explore.reply_reason('{"decision": "auto_credit", "reason": "Under 100 USD."}') == "Under 100 USD."
    assert explore.reply_reason("thinking... {\"decision\": \"x\", \"reason\": \"ok\"}") == "ok"
    assert explore.reply_reason("") == ""
    assert explore.reply_reason("not json") == ""


# ---------------------------------------------------------------- case explorer filters
def test_case_matrix_filters_by_label_disagreement_and_case_ids(res):
    by_case = {}
    for r in res.rows:
        by_case.setdefault(r["case_id"], []).append(r)
    label = res.rows[0]["label"]
    m = R.case_matrix(res, label=label)
    assert {x["case_id"] for x in m} == {c for c, rs in by_case.items() if rs[0]["label"] == label}
    dis = R.case_matrix(res, disagree=True)
    assert {x["case_id"] for x in dis} == {c for c, rs in by_case.items() if len({r["answer"] for r in rs}) > 1}
    some = sorted(by_case)[:3]
    assert {x["case_id"] for x in R.case_matrix(res, case_ids=some)} == set(some)


# ---------------------------------------------------------------- run tab helpers
def test_split_access():
    ok, failed = explore.split_access({"a": "ok", "b": "AccessDenied: no", "c": "ok"})
    assert ok == ["a", "c"] and failed == {"b": "AccessDenied: no"}


def test_live_feed_counts_right_wrong_cost_and_time():
    feed = explore.LiveFeed(total=4, started=100.0)
    feed.add("m1", {"case_id": "X-1", "answer": "a", "label": "a", "match": 1, "true_cost_usd": 0.001,
                    "latency_ms": 500, "error": ""})
    feed.add("m1", {"case_id": "X-2", "answer": "b", "label": "a", "match": 0, "true_cost_usd": 0.002,
                    "latency_ms": 700, "error": ""})
    feed.add("m2", None, step=2)
    assert feed.done == 4 and feed.right == 1 and feed.wrong == 1
    assert feed.cost_usd == pytest.approx(0.003)
    assert feed.elapsed_s(now=112.5) == pytest.approx(12.5)
    assert feed.skipped == ["m2"]
    recent = feed.recent(5)
    assert [x["Case"] for x in recent] == ["X-2", "X-1"]
    assert recent[0]["Result"] == "Wrong" and recent[1]["Result"] == "Right"
    s = feed.summary(now=112.5)
    assert s["done"] == 4 and s["total"] == 4 and s["right"] == 1 and s["wrong"] == 1
