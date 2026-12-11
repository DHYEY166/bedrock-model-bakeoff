"""Retry mode for checker runs: answer (the retry shows the rules' decision) or facts (it does not)."""
import json
from pathlib import Path

import pytest

from bakeoff import policy_check as pc, report, runner
from bakeoff.cli import main, parse_args
from bakeoff.paths import FULL_TASK
from bakeoff.task import load_task


def reply(decision):
    facts = {"same_order_duplicate": {"value": "no", "quote": None, "source": None},
             "signed_delivery_proof": {"value": "no", "quote": None, "source": None}}
    return json.dumps({"decision": decision, "confidence": 0.9, "policy_clause": "P2", "reason": "r",
                       "missing_info": [], "facts": facts})


class FakeClient:
    simulated = True

    def __init__(self, replies):
        self.replies = list(replies)
        self.messages = []

    def converse(self, modelId, messages, system=None, inferenceConfig=None, **kw):
        self.messages.append(messages)
        return {"output": {"message": {"content": [{"text": self.replies.pop(0)}]}}, "stopReason": "end_turn",
                "usage": {"inputTokens": 100, "outputTokens": 20}, "metrics": {"latencyMs": 100}}


@pytest.fixture(scope="module")
def full():
    return load_task(config=FULL_TASK)


def disagreeing_case(full):
    """A bundled case whose rule decision, with no judgment facts, is not request_info."""
    rules = pc.load_rules()
    for c in full.cases:
        d = pc.decide(dict(c, same_order_duplicate="no", signed_delivery_proof="no"), rules)
        if d.decision not in ("request_info",):
            return c, d
    pytest.skip("no suitable case")


def test_default_retry_mode_is_answer():
    # Updated: facts is now the default retry mode.
    assert parse_args([]).retry_mode == "facts"
    assert runner.RunConfig().retry_mode == "facts"


def test_facts_mode_retry_text_hides_the_rules_decision():
    rule = pc.RuleDecision("auto_credit", "P2")
    facts = {"same_order_duplicate": {"value": "yes", "quote": "charged twice", "source": "customer_narrative"},
             "signed_delivery_proof": {"value": "no", "quote": None, "source": None}}
    text = pc.build_retry_prompt("request_info", rule, facts, {"amount_usd": "50"}, mode="facts")
    assert "Rules decision" not in text and "P2" not in text and "auto_credit" not in text
    assert "does not match the policy rules" in text
    assert "Your decision: request_info" in text
    assert "same_order_duplicate = yes" in text and "charged twice" in text
    assert "- amount_usd = 50" in text


def test_answer_mode_retry_text_is_unchanged():
    rule = pc.RuleDecision("auto_credit", "P2")
    a = pc.build_retry_prompt("request_info", rule, {}, {"amount_usd": "50"})
    b = pc.build_retry_prompt("request_info", rule, {}, {"amount_usd": "50"}, mode="answer")
    assert a == b and "Rules decision: auto_credit (rule P2)" in a


def test_checked_case_sends_the_facts_mode_retry(full):
    case, rule = disagreeing_case(full)
    client = FakeClient([reply("request_info"), reply(rule.decision)])
    row, _, _ = runner.run_case_checked(client, full, "m", case, {}, 1000, retry_mode="facts")
    sent = client.messages[1][-1]["content"][0]["text"]
    assert "POLICY CHECK" in sent and "Rules decision" not in sent
    assert row["checker_retry"] == 1


def test_cli_records_and_shows_the_retry_mode(tmp_path):
    out = tmp_path / "facts"
    assert main(["--mock", "--with-checker", "--retry-mode", "facts", "--models",
                 "us.amazon.ergo-1.0,qwen.qwen3-32b-v1:0", "--per-split", "5", "--out-dir", str(out)]) == 0
    assert json.loads((out / "run.json").read_text())["retry_mode"] == "facts"
    md = (out / "summary.md").read_text()
    assert "Retry mode: facts" in md and "not told the answer" in md


def test_cli_default_retry_mode_is_answer(tmp_path):
    # Updated: facts is now the default retry mode.
    out = tmp_path / "ans"
    main(["--mock", "--with-checker", "--models", "us.amazon.ergo-1.0", "--per-split", "3", "--out-dir", str(out)])
    assert json.loads((out / "run.json").read_text())["retry_mode"] == "facts"
    md = (out / "summary.md").read_text()
    assert "Retry mode: facts" in md and "not told the answer" in md


def test_rescore_keeps_the_retry_mode(tmp_path):
    out = tmp_path / "facts"
    main(["--mock", "--with-checker", "--retry-mode", "facts", "--models", "us.amazon.ergo-1.0",
          "--per-split", "3", "--out-dir", str(out)])
    assert main(["--rescore", str(out)]) == 0
    assert json.loads((out / "run.json").read_text())["retry_mode"] == "facts"
    assert "Retry mode: facts" in (out / "summary.md").read_text()


def test_retry_mode_without_checker_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        main(["--mock", "--retry-mode", "facts", "--models", "us.amazon.ergo-1.0", "--limit", "2",
              "--out-dir", str(tmp_path / "x")])


def test_app_shows_the_retry_mode_and_offers_the_choice(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    main(["--mock", "--with-checker", "--retry-mode", "facts", "--models", "us.amazon.ergo-1.0",
          "--per-split", "3", "--out-dir", str(tmp_path / "results" / "wc-facts")])
    monkeypatch.chdir(tmp_path)
    app = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
    at = AppTest.from_file(app, default_timeout=90).run()
    assert not at.exception
    shown = "\n".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "Retry mode: facts" in shown
    at.toggle(key="with_checker").set_value(True).run()
    assert at.radio(key="retry_mode").options == ["facts", "answer"]  # facts first, it is the default
