"""Accuracy floor for the ship pick.

The composite score is 0.6 correctness, 0.2 cost and 0.2 latency. A cheap and fast model
can win it with low accuracy. The floor says a model must reach a minimum exact match
accuracy (0.90 by default) before it can be the ship pick.
"""
import csv
import json
import shutil
from pathlib import Path

import pytest

from bakeoff import report, scoring
from bakeoff.cli import main
from bakeoff.pricing import load_prices

FIXTURE = Path(__file__).parent / "fixtures" / "full_run_74"
QWEN = "qwen.qwen3-32b-v1:0"
GPT120 = "openai.gpt-oss-120b-1:0"
GPT20 = "openai.gpt-oss-20b-1:0"
ERGO = "us.amazon.ergo-1.0"
MISTRAL = "mistral.mistral-large-3-675b-instruct"
NOVA = "us.amazon.nova-2-lite-v1:0"
DEEPSEEK = "deepseek.v3.2"
FULL_RUN_ORDER = [QWEN, GPT120, GPT20, ERGO, MISTRAL, NOVA, DEEPSEEK]
FLOOR_ORDER = [GPT120, ERGO, QWEN, GPT20, MISTRAL, NOVA, DEEPSEEK]


def fixture_copy(tmp_path, name="full-run"):
    dst = tmp_path / name
    shutil.copytree(FIXTURE, dst)
    return dst


def read_summary(d):
    return list(csv.DictReader(open(Path(d) / "summary.csv")))


def fixture_summary(min_accuracy=None):
    rows = report.read_csv(FIXTURE / "rows.csv")
    judge_rows = report.read_csv(FIXTURE / "judge.csv")
    prices = load_prices()["models"]
    if min_accuracy is None:
        return scoring.summarize(rows, judge_rows, prices)
    return scoring.summarize(rows, judge_rows, prices, min_accuracy=min_accuracy)


def simple_rows(model, matches, latency, tokens=(1000, 100)):
    return [{"model_id": model, "case_id": str(i), "label": "a", "answer": "a" if m else "b",
             "match": int(m), "json_valid_first": 1, "repair_retry": 0, "input_tokens": tokens[0],
             "output_tokens": tokens[1], "true_cost_usd": "", "latency_ms": latency, "error": ""}
            for i, m in enumerate(matches)]


PRICES = {"cheap": {"input": 0.1, "output": 0.4}, "good": {"input": 1.0, "output": 4.0}}


# ------------------------------------------------------------------ fixture itself
def test_fixture_matches_the_real_full_run_before_the_floor():
    summary = read_summary(FIXTURE)
    assert [s["model_id"] for s in summary] == FULL_RUN_ORDER
    assert [s["accuracy"] for s in summary] == ["0.7027", "0.9595", "0.8919", "0.9459", "0.6622", "0.6216", "0.6081"]
    assert [s["composite"] for s in summary] == ["0.8216", "0.7119", "0.6916", "0.646", "0.6293", "0.5894", "0.5026"]
    assert "Ship: qwen.qwen3-32b-v1:0" in (FIXTURE / "summary.md").read_text()


# ------------------------------------------------------------------ scoring
def test_default_floor_is_90_percent():
    assert scoring.DEFAULT_MIN_ACCURACY == 0.90


def test_floor_puts_models_that_pass_first():
    summary, _, _ = fixture_summary()
    assert [s["model_id"] for s in summary] == FLOOR_ORDER
    passes = {s["model_id"]: s["meets_accuracy_floor"] for s in summary}
    assert passes[GPT120] is True and passes[ERGO] is True
    for m in (QWEN, GPT20, MISTRAL, NOVA, DEEPSEEK):
        assert passes[m] is False


def test_floor_does_not_change_the_composite_scores():
    summary, _, _ = fixture_summary()
    comp = {s["model_id"]: s["composite"] for s in summary}
    assert comp == {QWEN: 0.8216, GPT120: 0.7119, GPT20: 0.6916, ERGO: 0.646,
                    MISTRAL: 0.6293, NOVA: 0.5894, DEEPSEEK: 0.5026}


def test_floor_can_be_changed():
    summary, _, _ = fixture_summary(min_accuracy=0.85)
    assert [s["model_id"] for s in summary][:3] == [GPT120, GPT20, ERGO]
    summary, _, _ = fixture_summary(min_accuracy=0.0)
    assert [s["model_id"] for s in summary] == FULL_RUN_ORDER
    assert all(s["meets_accuracy_floor"] is True for s in summary)


def test_accuracy_exactly_at_the_floor_passes():
    rows = simple_rows("cheap", [1] * 9 + [0], 500) + simple_rows("good", [1] * 10, 900)
    summary, _, _ = scoring.summarize(rows, prices=PRICES)
    by = {s["model_id"]: s for s in summary}
    assert by["cheap"]["accuracy"] == 0.9 and by["cheap"]["meets_accuracy_floor"] is True


def test_floor_uses_exact_match_even_when_the_judge_is_the_correctness_source():
    # cheap is fast and cheap with a high judge score, but its exact match is 50%
    rows = simple_rows("cheap", [1, 1, 0, 0], 500) + simple_rows("good", [1, 1, 1, 1], 900)
    judge_rows = [{"model_id": "cheap", "judge_score": 10}] * 4 + [{"model_id": "good", "judge_score": 8}] * 4
    summary, _, _ = scoring.summarize(rows, judge_rows, PRICES, correctness="judge")
    by = {s["model_id"]: s for s in summary}
    assert by["cheap"]["meets_accuracy_floor"] is False
    assert scoring.verdict(summary).startswith("Ship: good")


# ------------------------------------------------------------------ verdict
def test_verdict_ships_the_best_model_above_the_floor():
    summary, _, _ = fixture_summary()
    text = scoring.verdict(summary)
    assert text.startswith("Ship: openai.gpt-oss-120b-1:0")
    assert "90%" in text
    assert "Ship: qwen" not in text


def test_verdict_says_when_no_model_meets_the_bar():
    summary, _, _ = fixture_summary(min_accuracy=0.97)
    text = scoring.verdict(summary)
    assert "Ship:" not in text
    assert "No model meets the 97% accuracy bar" in text
    assert GPT120 in text and "96.0%" in text


def test_verdict_names_the_most_accurate_model_when_none_pass():
    rows = simple_rows("cheap", [1, 1, 0, 0, 0], 500) + simple_rows("good", [1, 1, 1, 0, 0], 900)
    summary, _, _ = scoring.summarize(rows, prices=PRICES)
    text = scoring.verdict(summary)
    assert "Ship:" not in text and "good" in text and "60.0%" in text


def test_close_call_only_compares_models_above_the_floor():
    summary, _, _ = fixture_summary()
    # ergo is the only other model above the floor, and it is more than 0.02 behind
    assert "Close call" not in scoring.verdict(summary)


# ------------------------------------------------------------------ markdown and csv
def test_markdown_marks_models_below_the_floor():
    summary, notes, used = fixture_summary()
    rows = report.read_csv(FIXTURE / "rows.csv")
    md = report.summary_markdown(summary, notes, used, rows)
    lines = {line.split("|")[1].strip(): line for line in md.splitlines() if line.startswith("|")}
    assert "below 90% floor" in lines[QWEN]
    assert "below 90% floor" in lines[GPT20]
    assert "below 90% floor" not in lines[GPT120]
    assert "below 90% floor" not in lines[ERGO]
    assert "floor" in md.lower()
    order = [md.index("| " + m + " ") for m in FLOOR_ORDER]
    assert order == sorted(order)


def test_split_table_follows_the_leaderboard_order():
    summary, notes, used = fixture_summary()
    rows = report.read_csv(FIXTURE / "rows.csv")
    md = report.summary_markdown(summary, notes, used, rows)
    split_part = md[md.index("### Results by split"):]
    order = [split_part.index("| " + m + " ") for m in FLOOR_ORDER]
    assert order == sorted(order)


def test_summary_csv_has_the_floor_column(tmp_path):
    d = fixture_copy(tmp_path)
    assert main(["--rescore", str(d)]) == 0
    summary = read_summary(d)
    assert "meets_accuracy_floor" in summary[0]
    by = {s["model_id"]: s["meets_accuracy_floor"] for s in summary}
    assert by[GPT120] == "True" and by[QWEN] == "False"


# ------------------------------------------------------------------ CLI: runs
def test_cli_default_floor_is_saved_in_run_json(tmp_path):
    out = tmp_path / "o"
    assert main(["--mock", "--models", "us.amazon.ergo-1.0,openai.gpt-oss-20b-1:0", "--per-split", "4",
                 "--out-dir", str(out)]) == 0
    run = json.loads((out / "run.json").read_text())
    assert run["min_accuracy"] == 0.90
    assert "meets_accuracy_floor" in open(out / "summary.csv").readline()


def test_cli_min_accuracy_flag(tmp_path):
    out = tmp_path / "o"
    assert main(["--mock", "--models", "us.amazon.ergo-1.0,openai.gpt-oss-20b-1:0", "--per-split", "4",
                 "--min-accuracy", "0.99", "--out-dir", str(out)]) == 0
    run = json.loads((out / "run.json").read_text())
    assert run["min_accuracy"] == 0.99
    assert "Ship:" not in (out / "summary.md").read_text()
    assert "No model meets the 99% accuracy bar" in (out / "summary.md").read_text()


def test_cli_rejects_a_floor_outside_0_to_1(tmp_path, capsys):
    for bad in ("1.5", "-0.1"):
        with pytest.raises(SystemExit):
            main(["--mock", "--models", ERGO, "--limit", "2", "--min-accuracy", bad,
                  "--out-dir", str(tmp_path / "o")])


# ------------------------------------------------------------------ CLI: rescore
def test_rescore_picks_gpt_oss_120b_on_the_full_run(tmp_path, capsys):
    d = fixture_copy(tmp_path)
    assert main(["--rescore", str(d)]) == 0
    md = (d / "summary.md").read_text()
    assert "**Ship: openai.gpt-oss-120b-1:0" in md
    assert [s["model_id"] for s in read_summary(d)] == FLOOR_ORDER
    assert "Ship: openai.gpt-oss-120b-1:0" in capsys.readouterr().out
    run = json.loads((d / "run.json").read_text())
    assert run["min_accuracy"] == 0.90


def test_rescore_makes_no_model_calls(tmp_path, monkeypatch):
    from bakeoff import clients

    def boom(*a, **k):
        raise AssertionError("rescore must not call a model")

    monkeypatch.setattr(clients, "runtime_client", boom)
    monkeypatch.setattr(clients, "control_client", boom)
    d = fixture_copy(tmp_path)
    assert main(["--rescore", str(d)]) == 0


def test_rescore_keeps_the_saved_answers_and_rows(tmp_path):
    d = fixture_copy(tmp_path)
    before = {n: (d / n).read_bytes() for n in ("rows.csv", "judge.csv")}
    main(["--rescore", str(d)])
    assert {n: (d / n).read_bytes() for n in before} == before
    assert (d / "by_split.csv").exists()


def test_rescore_keeps_the_run_details_in_the_summary(tmp_path):
    d = fixture_copy(tmp_path)
    main(["--rescore", str(d)])
    md = (d / "summary.md").read_text()
    assert "Region: us-east-1" in md
    assert "Blind judge cost (not part of any model's cost): $0.079812" in md
    assert "Card dispute triage" in md


def test_rescore_with_another_floor(tmp_path):
    d = fixture_copy(tmp_path)
    assert main(["--rescore", str(d), "--min-accuracy", "0.97"]) == 0
    md = (d / "summary.md").read_text()
    assert "No model meets the 97% accuracy bar" in md and "Ship:" not in md
    assert json.loads((d / "run.json").read_text())["min_accuracy"] == 0.97


def test_rescore_uses_the_floor_saved_in_run_json_when_none_is_given(tmp_path):
    d = fixture_copy(tmp_path)
    main(["--rescore", str(d), "--min-accuracy", "0.85"])
    main(["--rescore", str(d)])
    assert json.loads((d / "run.json").read_text())["min_accuracy"] == 0.85
    assert [s["model_id"] for s in read_summary(d)][:3] == [GPT120, GPT20, ERGO]


def test_rescore_to_another_folder_leaves_the_source_alone(tmp_path):
    d = fixture_copy(tmp_path)
    out = tmp_path / "rescored"
    before = (d / "summary.md").read_bytes()
    assert main(["--rescore", str(d), "--out-dir", str(out)]) == 0
    assert (d / "summary.md").read_bytes() == before
    assert "**Ship: openai.gpt-oss-120b-1:0" in (out / "summary.md").read_text()
    for n in ("rows.csv", "judge.csv", "run.json", "summary.csv", "by_split.csv"):
        assert (out / n).exists(), n


def test_rescore_keeps_the_weights_of_the_run(tmp_path):
    d = fixture_copy(tmp_path)
    run = json.loads((d / "run.json").read_text())
    run["weights_requested"] = {"correctness": 1.0, "cost": 0.0, "latency": 0.0}
    (d / "run.json").write_text(json.dumps(run))
    main(["--rescore", str(d)])
    assert "1.00 correctness" in (d / "summary.md").read_text()


def test_rescore_missing_folder_is_a_clear_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(["--rescore", str(tmp_path / "nope")])
    assert "rows.csv" in str(e.value)


def test_score_only_also_applies_the_floor(tmp_path):
    d = fixture_copy(tmp_path)
    assert main(["--score-only", "--out-dir", str(d)]) == 0
    assert "**Ship: openai.gpt-oss-120b-1:0" in (d / "summary.md").read_text()
