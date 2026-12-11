"""Checker mode: the pick reason in the tables, one verdict, agrees-with-rules first try, and rescoring."""
import csv
import json
import shutil
from pathlib import Path

import pytest

from bakeoff import report, scoring
from bakeoff import results as R
from bakeoff.cli import main
from bakeoff.policy_check import build_retry_prompt
from bakeoff.pricing import load_prices

MODELS = "us.amazon.ergo-1.0,openai.gpt-oss-120b-1:0,qwen.qwen3-32b-v1:0"


@pytest.fixture(scope="module")
def checker_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("wcfix") / "with-checker"
    main(["--mock", "--with-checker", "--models", MODELS, "--out-dir", str(out)])
    return out


def old_format_copy(src, dst):
    """A saved checker run as the older version wrote it: the table marked by exact match accuracy only,
    and the plain-accuracy Ship line at the top."""
    shutil.copytree(src, dst)
    summary = report.read_csv(dst / "summary.csv")
    for s in summary:
        s.pop("floor_reason", None)
        s.pop("agrees_rules_first", None)
    report.write_csv(dst / "summary.csv", summary)
    rows = report.read_csv(dst / "rows.csv")
    weights = {"correctness": 0.6, "cost": 0.2, "latency": 0.2}
    plain, notes, used = scoring.summarize(rows, [], load_prices()["models"], "accuracy", weights)
    md = report.summary_markdown(plain, notes, used, rows, True, {}, None, "t", "us-east-1")
    (dst / "summary.md").write_text(md + "\n" + report.checker_markdown(summary, True))
    return dst


def table_after(md, heading_line_start):
    lines = md.splitlines()
    i = next(k for k, x in enumerate(lines) if x.startswith(heading_line_start)) if heading_line_start else 0
    j = next(k for k in range(i, len(lines)) if lines[k].startswith("|"))
    out = []
    for x in lines[j:]:
        if not x.startswith("|"):
            break
        out.append([c.strip() for c in x.strip("|").split("|")])
    return out


# ---------------------------------------------------------------- pick reason
def test_fail_reason_names_the_unsafe_errors():
    s = {"meets_accuracy_floor": False, "unsafe_errors": 2, "automation_coverage": 0.97, "accuracy": 0.96}
    assert scoring.checker_fail_reason(s, 0.9, 0.01) == "2 unsafe errors"
    s["unsafe_errors"] = 1
    assert scoring.checker_fail_reason(s, 0.9, 0.01) == "1 unsafe error"


def test_fail_reason_names_automatic_right():
    s = {"meets_accuracy_floor": False, "unsafe_errors": 0, "automation_coverage": 0.8}
    assert scoring.checker_fail_reason(s, 0.9, 0.01) == "below 90% automatic-right"


def test_fail_reason_is_ok_when_the_model_passes():
    assert scoring.checker_fail_reason({"meets_accuracy_floor": True}, 0.9, 0.01) == "ok"


def test_summary_has_a_reason_per_model(checker_run):
    for s in report.read_csv(checker_run / "summary.csv"):
        assert "floor_reason" in s


def test_tables_in_checker_summary_do_not_claim_a_low_accuracy(checker_run, tmp_path):
    d = old_format_copy(checker_run, tmp_path / "old")
    assert main(["--rescore", str(d)]) == 0
    md = (d / "summary.md").read_text()
    summary = {s["model_id"]: s for s in report.read_csv(d / "summary.csv")}
    for heading in ("| model | exact match", "| model | original"):
        table = table_after(md, heading)
        head, body = table[0], table[2:]
        col = len(head) - 1
        for row in body:
            s = summary[row[0]]
            text = row[col]
            if s["meets_accuracy_floor"] == "True":
                assert text == "ok"
            else:
                assert "below 90% floor" != text
                assert "unsafe error" in text or "automatic-right" in text
    assert "Only models with at least 90% exact match accuracy can be picked" not in md
    assert "The floor uses exact match accuracy" not in md


def test_checker_summary_has_one_verdict(checker_run, tmp_path):
    d = old_format_copy(checker_run, tmp_path / "old2")
    main(["--rescore", str(d)])
    md = (d / "summary.md").read_text()
    assert md.count("Ship") <= 1
    assert "**Ship: " not in md
    assert "with the checker" in md.lower()


def test_rescore_of_a_checker_run_keeps_the_checker_pick_rule(checker_run, tmp_path):
    d = old_format_copy(checker_run, tmp_path / "old3")
    main(["--rescore", str(d)])
    assert json.loads((d / "run.json").read_text())["with_checker"] is True
    summary = report.read_csv(d / "summary.csv")
    assert all("unsafe_errors" in s and s["unsafe_errors"] != "" for s in summary)
    assert "Model alone vs with checker" in (d / "summary.md").read_text()


def test_app_loader_gives_the_checker_reason(checker_run, tmp_path):
    d = old_format_copy(checker_run, tmp_path / "old4")
    main(["--rescore", str(d)])
    board = R.leaderboard(R.load_results(d))
    for b in board:
        if b["below_floor"]:
            assert b["floor_note"] and "below 90% floor" != b["floor_note"]


# ---------------------------------------------------------------- agrees with rules first try
def test_agrees_with_rules_first_try(checker_run):
    rows = report.read_csv(checker_run / "rows.csv")
    summary = {s["model_id"]: s for s in report.read_csv(checker_run / "summary.csv")}
    for mid, s in summary.items():
        mine = [r for r in rows if r["model_id"] == mid and r["label"]]
        agree = sum(1 for r in mine if r["rule_decision"] and r["model_answer"] == r["rule_decision"])
        assert float(s["agrees_rules_first"]) == pytest.approx(round(agree / len(mine), 4))
    assert "Agrees with rules first try" in (checker_run / "summary.md").read_text()


def test_rescore_adds_agrees_column_to_an_old_checker_run(checker_run, tmp_path):
    d = old_format_copy(checker_run, tmp_path / "old5")
    main(["--rescore", str(d)])
    assert "agrees_rules_first" in report.read_csv(d / "summary.csv")[0]
    assert "Agrees with rules first try" in (d / "summary.md").read_text()


def test_no_fact_labels_are_claimed():
    # The bundled data has no labels for the judgment facts, so no fact accuracy is reported.
    for name in ("disputes.csv", "disputes_holdout.csv"):
        header = (Path(__file__).resolve().parents[1] / "src/bakeoff/data/disputes" / name).read_text().splitlines()[0]
        assert "same_order_duplicate" not in header and "signed_delivery_proof" not in header


def test_retry_message_reveals_the_rules_decision():
    from bakeoff import policy_check as pc
    rules = pc.load_rules()
    rule = pc.RuleDecision("auto_credit", "P2")
    text = build_retry_prompt("request_info", rule, {"same_order_duplicate": {"value": "no"}}, {"amount_usd": "50"})
    assert "Rules decision: auto_credit (rule P2)" in text


def test_top_table_header_says_pick_rule_in_checker_mode(checker_run):
    md = checker_run.joinpath("summary.md").read_text()
    top = table_after(md, "| model | exact match")
    assert top[0][-1] == "pick rule"
