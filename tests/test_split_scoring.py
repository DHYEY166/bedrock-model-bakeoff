import csv
import json

import pytest

from bakeoff import report, scoring
from bakeoff.cli import main


def row(model, case, split, label, answer, cost_in=1000, cost_out=100, ms=1000):
    return {"model_id": model, "case_id": case, "split": split, "label": label, "answer": answer,
            "match": int(label == answer), "json_valid_first": 1, "repair_retry": 0, "input_tokens": cost_in,
            "output_tokens": cost_out, "first_cost_usd": "", "true_cost_usd": "", "latency_ms": ms,
            "bedrock_latency_ms": "", "stop_reason": "end_turn", "error": "", "mock": 0}


ROWS = [row("a", "1", "original", "x", "x"), row("a", "2", "original", "x", "y"),
        row("a", "3", "holdout", "x", "x"), row("a", "4", "holdout", "y", "y"),
        row("b", "1", "original", "x", "x"), row("b", "2", "original", "x", "x"),
        row("b", "3", "holdout", "x", "y"), row("b", "4", "holdout", "y", "x")]
PRICES = {"a": {"input": 1.0, "output": 2.0}, "b": {"input": 2.0, "output": 4.0}}


def test_summary_has_accuracy_per_split():
    summary, _, _ = scoring.summarize(ROWS, (), PRICES)
    by = {s["model_id"]: s for s in summary}
    assert by["a"]["accuracy_original"] == 0.5 and by["a"]["accuracy_holdout"] == 1.0
    assert by["b"]["accuracy_original"] == 1.0 and by["b"]["accuracy_holdout"] == 0.0
    assert by["a"]["cases_original"] == 2 and by["a"]["cases_holdout"] == 2


def test_summary_without_splits_has_no_split_columns():
    plain = [{k: v for k, v in r.items() if k != "split"} for r in ROWS]
    summary, _, _ = scoring.summarize(plain, (), PRICES)
    assert not any(k.startswith("accuracy_") for k in summary[0])
    assert scoring.summarize_by_split(plain, PRICES) == []


def test_summarize_by_split_rows():
    rows = scoring.summarize_by_split(ROWS, PRICES)
    assert len(rows) == 4
    a_hold = next(r for r in rows if r["model_id"] == "a" and r["split"] == "holdout")
    assert a_hold["cases"] == 2 and a_hold["accuracy"] == 1.0
    assert a_hold["true_cost_usd"] == pytest.approx(2 * (1000 * 1.0 + 100 * 2.0) / 1e6)
    assert a_hold["latency_p50_ms"] == 1000


def test_markdown_has_a_split_section():
    summary, notes, used = scoring.summarize(ROWS, (), PRICES)
    md = report.summary_markdown(summary, notes, used, ROWS)
    assert "Results by split" in md
    assert "original" in md and "holdout" in md
    assert "-50.0 pts" in md or "+50.0 pts" in md


def test_markdown_without_splits_has_no_split_section():
    plain = [{k: v for k, v in r.items() if k != "split"} for r in ROWS]
    summary, notes, used = scoring.summarize(plain, (), PRICES)
    assert "Results by split" not in report.summary_markdown(summary, notes, used, plain)


def test_cli_full_mock_run_writes_split_files(tmp_path, capsys):
    out = tmp_path / "o"
    assert main(["--mock", "--models", "us.amazon.ergo-1.0,openai.gpt-oss-120b-1:0",
                 "--per-split", "4", "--out-dir", str(out)]) == 0
    rows = list(csv.DictReader(open(out / "rows.csv")))
    assert len(rows) == 16 and {r["split"] for r in rows} == {"original", "holdout"}
    by_split = list(csv.DictReader(open(out / "by_split.csv")))
    assert len(by_split) == 4
    summary = list(csv.DictReader(open(out / "summary.csv")))
    assert "accuracy_holdout" in summary[0]
    run = json.loads((out / "run.json").read_text())
    assert run["splits"] == {"original": 4, "holdout": 4}
    assert "Results by split" in (out / "summary.md").read_text()


def test_cli_dataset_choice(tmp_path):
    out = tmp_path / "o"
    assert main(["--mock", "--models", "us.amazon.ergo-1.0", "--dataset", "holdout", "--out-dir", str(out)]) == 0
    rows = list(csv.DictReader(open(out / "rows.csv")))
    assert len(rows) == 34 and {r["split"] for r in rows} == {"holdout"}


def test_cli_default_dataset_is_all_74(tmp_path):
    out = tmp_path / "o"
    assert main(["--mock", "--models", "us.amazon.ergo-1.0", "--out-dir", str(out)]) == 0
    assert len(list(csv.DictReader(open(out / "rows.csv")))) == 74


def test_default_run_uses_the_seven_model_lineup(tmp_path, capsys):
    out = tmp_path / "o"
    assert main(["--mock", "--limit", "2", "--out-dir", str(out)]) == 0
    rows = list(csv.DictReader(open(out / "rows.csv")))
    assert len({r["model_id"] for r in rows}) == 7


def test_score_only_keeps_split_columns(tmp_path):
    out = tmp_path / "o"
    main(["--mock", "--models", "us.amazon.ergo-1.0,openai.gpt-oss-120b-1:0", "--per-split", "3", "--out-dir", str(out)])
    (out / "summary.md").unlink()
    assert main(["--score-only", "--out-dir", str(out)]) == 0
    assert "Results by split" in (out / "summary.md").read_text()
    assert "accuracy_holdout" in open(out / "summary.csv").readline()
