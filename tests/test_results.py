import shutil

import pytest

from bakeoff import results as R
from bakeoff.paths import EXAMPLE_RESULTS


def test_load_results(mock_results_dir):
    r = R.load_results(mock_results_dir)
    assert r.mock is True
    assert r.splits == ["original", "holdout"]
    assert len(r.summary) == 3          # the Anthropic model is skipped in mock mode
    assert isinstance(r.summary[0]["accuracy"], float)
    assert isinstance(r.summary[0]["latency_p50_ms"], float)
    assert r.skipped and "us.anthropic.claude-3-5-haiku-20241022-v1:0" in r.skipped
    assert r.judge_rows and r.answers
    assert r.case_count == 16


def test_missing_folder_raises():
    with pytest.raises(R.ResultsNotFound):
        R.load_results("does/not/exist")


def test_summary_is_rebuilt_from_rows_when_missing(mock_results_dir, tmp_path):
    dest = tmp_path / "copy"
    shutil.copytree(mock_results_dir, dest)
    (dest / "summary.csv").unlink()
    r = R.load_results(dest)
    assert len(r.summary) == 3 and r.summary[0]["composite"] != ""


def test_rows_from_an_old_run_without_split_column(mock_results_dir, tmp_path):
    import csv
    dest = tmp_path / "old"
    shutil.copytree(mock_results_dir, dest)
    rows = list(csv.DictReader(open(dest / "rows.csv")))
    for row in rows:
        row.pop("split")
    with open(dest / "rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (dest / "summary.csv").unlink()
    r = R.load_results(dest)
    assert r.splits == [] and R.per_split(r) == []


def test_find_result_dirs_newest_first(mock_results_dir, tmp_path, monkeypatch):
    root = tmp_path / "results"
    root.mkdir()
    a, b = root / "run1", root / "run2"
    shutil.copytree(mock_results_dir, a)
    shutil.copytree(mock_results_dir, b)
    import os
    os.utime(a / "rows.csv", (1_000_000, 1_000_000))
    (root / "empty").mkdir()
    monkeypatch.chdir(tmp_path)
    found = R.find_result_dirs()
    assert [d.label for d in found] == ["run2", "run1"]
    assert R.find_result_dirs(tmp_path / "nothing") == []


def test_find_result_dirs_sees_the_results_folder_itself(mock_results_dir, tmp_path, monkeypatch):
    shutil.copytree(mock_results_dir, tmp_path / "results")
    monkeypatch.chdir(tmp_path)
    assert [d.label for d in R.find_result_dirs()] == ["results"]


def test_leaderboard_is_ranked_with_names(mock_results_dir):
    r = R.load_results(mock_results_dir)
    board = R.leaderboard(r)
    assert [b["rank"] for b in board] == [1, 2, 3]
    assert board[0]["model_id"] == r.summary[0]["model_id"]
    assert board[0]["is_winner"] and not board[1]["is_winner"]
    assert board[0]["name"] and board[0]["provider"]
    assert "accuracy_holdout" in board[0] and "accuracy_original" in board[0]


def test_display_name_uses_the_price_file_and_falls_back():
    assert R.display_name("us.amazon.ergo-1.0") == "Amazon Ergo 1.0"
    assert R.display_name("x.unknown-model") == "x.unknown-model"
    assert R.provider_of("openai.gpt-oss-20b-1:0") == "OpenAI"


def test_kpis(mock_results_dir):
    r = R.load_results(mock_results_dir)
    k = R.kpis(r)
    top = r.summary[0]
    assert k["winner"]["model_id"] == top["model_id"]
    assert k["accuracy"] == top["accuracy"] and k["latency_p50_ms"] == top["latency_p50_ms"]
    assert k["cost_per_1k"] == float(top["cost_per_1k_cases_usd"])
    assert k["cases"] == 16 and k["models"] == 3
    assert k["cheapest"]["model_id"] in {s["model_id"] for s in r.summary}
    assert k["best_accuracy"]["accuracy"] == max(s["accuracy"] for s in r.summary)


def test_kpis_none_without_a_scored_model():
    empty = R.Results(source="x", path=None, summary=[], rows=[], judge_rows=[], run={}, answers={}, notes=[],
                      skipped={}, mock=False, splits=[], case_count=0)
    assert R.kpis(empty) is None and R.leaderboard(empty) == []


def test_per_split_table(mock_results_dir):
    r = R.load_results(mock_results_dir)
    rows = R.per_split(r)
    assert len(rows) == 6 and {x["split"] for x in rows} == {"original", "holdout"}
    assert all(0 <= x["accuracy"] <= 1 and x["cases"] == 8 for x in rows)
    assert all(x["name"] for x in rows)


def test_case_matrix_filters(mock_results_dir):
    r = R.load_results(mock_results_dir)
    full = R.case_matrix(r)
    assert len(full) == 16 and {"case_id", "split", "label", "misses"} <= set(full[0])
    assert len([c for c in full if c["split"] == "holdout"]) == 8
    assert all(x["split"] == "holdout" for x in R.case_matrix(r, split="holdout"))
    misses = R.case_matrix(r, only_misses=True)
    assert all(x["misses"] > 0 for x in misses) and len(misses) <= 16
    assert [c["case_id"] for c in R.case_matrix(r, query="H-200")] == [c["case_id"] for c in full if "H-200" in c["case_id"]]


def test_case_detail_has_answer_vs_label(mock_results_dir):
    r = R.load_results(mock_results_dir)
    cid = R.case_matrix(r)[0]["case_id"]
    d = R.case_detail(r, cid)
    assert len(d) == 3
    assert {"model_id", "name", "answer", "label", "match", "latency_ms", "cost_usd", "raw"} <= set(d[0])
    assert all(x["label"] == d[0]["label"] for x in d)
    assert any(x["raw"] for x in d)


def test_case_input_comes_from_the_bundled_cases_and_never_shows_hidden_columns():
    shown = R.case_input("H-2001")
    assert shown["amount_usd"] == "99.99"
    assert not ({"label", "label_rationale", "kind", "split"} & set(shown))
    assert R.case_input("not-a-case") is None
    assert R.case_rationale("H-2001").startswith("P2")
    assert R.case_rationale("D-1001") == ""


def test_bundled_example_results_load():
    r = R.load_results(EXAMPLE_RESULTS)
    assert r.mock is True and r.case_count == 74 and len(r.summary) == 7
    assert r.splits == ["original", "holdout"]
    assert R.kpis(r)["winner"]["model_id"]
