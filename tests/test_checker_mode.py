"""With-checker mode: the policy rules from the triage repo run on each model's answer."""
import json
import sys
from pathlib import Path

import pytest

from bakeoff import estimate, policy_check, runner, scoring
from bakeoff.cli import main
from bakeoff.paths import DATA_DIR, FULL_TASK
from bakeoff.pricing import load_prices
from bakeoff.sync_data import FILES
from bakeoff.task import load_task

TRIAGE = Path(__file__).resolve().parents[2] / "bedrock-dispute-triage"
ORDER = ["P3", "P9", "P8", "P1", "P5", "P4", "P6", "P2", "P7"]


@pytest.fixture(scope="module")
def full():
    return load_task(config=FULL_TASK)


def test_rules_file_is_bundled_and_synced():
    assert ("data/policy_rules.yaml", "policy_rules.yaml") in FILES
    rules = policy_check.load_rules()
    assert rules.order == ORDER
    assert set(rules.rules) == set(ORDER)


def test_policy_md_rule_order_matches_the_rules_file():
    text = (DATA_DIR / "disputes" / "policy.md").read_text()
    section = text.split("## Rule order")[1].split("\n## ")[0]
    found = [p for p in __import__("re").findall(r"\bP\d\b", section)]
    seen = list(dict.fromkeys(found))
    assert seen[: len(ORDER)] == ORDER


@pytest.mark.skipif(not (TRIAGE / "data" / "policy_rules.yaml").exists(), reason="no triage clone next to this repo")
def test_vendored_rules_match_the_triage_repo(full):
    assert (TRIAGE / "data" / "policy_rules.yaml").read_text() == policy_check.RULES_PATH.read_text()
    sys.path.insert(0, str(TRIAGE / "src"))
    try:
        from dispute_triage import policy_engine as pe
    except Exception:  # noqa: BLE001
        pytest.skip("triage package cannot be imported here")
    theirs, ours = pe.load_rules(TRIAGE / "data" / "policy_rules.yaml"), policy_check.load_rules()
    for case in full.cases:
        for dup in ("yes", "no", "unsure"):
            for signed in ("yes", "no"):
                facts = dict(case, same_order_duplicate=dup, signed_delivery_proof=signed)
                a, b = pe.decide(facts, theirs), policy_check.decide(facts, ours)
                assert (a.decision, a.rule_id) == (b.decision, b.rule_id)


def base_case(**kw):
    c = {"dispute_id": "X-1", "amount_usd": "50", "days_since_transaction": "10", "customer_reason": "wrong_amount",
         "three_ds_authenticated": "True", "prior_disputes_90d": "0", "merchant_evidence": "none provided",
         "customer_narrative": "I was charged twice for order 55.", "same_order_duplicate": "no",
         "signed_delivery_proof": "no"}
    c.update(kw)
    return c


def test_decide_follows_the_rule_order():
    rules = policy_check.load_rules()
    assert policy_check.decide(base_case(), rules).rule_id == "P2"
    fraud = base_case(customer_reason="fraud_unauthorized", three_ds_authenticated="False", amount_usd="5000")
    assert policy_check.decide(fraud, rules).decision == "escalate_fraud"
    assert policy_check.decide(base_case(amount_usd="5000"), rules).rule_id == "P8"


def test_quotes_are_checked_and_made_up_ones_are_downgraded():
    case = base_case()
    facts = policy_check.parse_facts({"same_order_duplicate": {"value": "yes", "quote": "charged twice for order 55",
                                                               "source": "customer_narrative"},
                                      "signed_delivery_proof": {"value": "yes", "quote": "signed by J. Doe",
                                                                "source": "merchant_evidence"}})
    problems = policy_check.verify_quotes(facts, case)
    assert facts["same_order_duplicate"]["value"] == "yes"
    assert facts["signed_delivery_proof"]["value"] == "no"
    assert len(problems) == 1


def test_checked_prompt_asks_for_facts_and_hides_label_notes(full):
    holdout = [c for c in full.cases if full.split_of(c) == "holdout"]
    for c in holdout[:10]:
        p = policy_check.build_checked_prompt(full, c)
        assert "same_order_duplicate" in p and "signed_delivery_proof" in p
        assert c["label_rationale"] not in p and '"kind"' not in p and '"label"' not in p


class FakeClient:
    simulated = True

    def __init__(self, replies):
        self.replies = list(replies)
        self.messages = []

    def converse(self, modelId, messages, system=None, inferenceConfig=None, **kw):
        self.messages.append(messages)
        text = self.replies.pop(0)
        return {"output": {"message": {"content": [{"text": text}]}}, "stopReason": "end_turn",
                "usage": {"inputTokens": 100, "outputTokens": 20}, "metrics": {"latencyMs": 100}}


NO_FACTS = {"same_order_duplicate": {"value": "no", "quote": None, "source": None},
            "signed_delivery_proof": {"value": "no", "quote": None, "source": None}}


def reply(decision):
    return json.dumps({"decision": decision, "confidence": 0.9, "policy_clause": "P2", "reason": "r",
                       "missing_info": [], "facts": NO_FACTS})


def p2_case(full):
    """A bundled case whose rule decision, with no judgment facts, is auto_credit."""
    rules = policy_check.load_rules()
    for c in full.cases:
        if policy_check.decide(dict(c, same_order_duplicate="no", signed_delivery_proof="no"), rules).decision \
                == "auto_credit":
            return c
    pytest.skip("no auto_credit case")


def test_checked_case_accepts_when_the_model_agrees(full):
    case = p2_case(full)
    row, _, _ = runner.run_case_checked(FakeClient([reply("auto_credit")]), full, "m", case, {}, 1000)
    assert row["model_answer"] == "auto_credit" and row["answer"] == "auto_credit"
    assert row["route"] == "accept" and row["checker_retry"] == 0 and row["rule_decision"] == "auto_credit"


def test_checked_case_retries_once_and_accepts_a_fix(full):
    case = p2_case(full)
    client = FakeClient([reply("request_info"), reply("auto_credit")])
    row, _, _ = runner.run_case_checked(client, full, "m", case, {}, 1000)
    assert row["model_answer"] == "request_info" and row["answer"] == "auto_credit"
    assert row["checker_retry"] == 1 and row["route"] == "accept"
    assert "POLICY CHECK" in client.messages[1][-1]["content"][0]["text"]
    assert row["input_tokens"] == 200


def test_checked_case_goes_to_a_person_when_it_still_disagrees(full):
    case = p2_case(full)
    row, _, _ = runner.run_case_checked(FakeClient([reply("request_info"), reply("request_info")]), full, "m",
                                        case, {}, 1000)
    assert row["answer"] == "human_review" and row["route"] == "human_review"
    assert row["match"] == int(case["label"] == "human_review")
    assert row["model_match"] == int(case["label"] == "request_info")


def test_summarize_checked_reports_safety_and_cost_numbers():
    def r(model, label, model_answer, answer, retry=0, cost=0.001, first=0.0008, ms=100, first_ms=80):
        return {"model_id": model, "case_id": f"{model}-{label}-{model_answer}-{answer}-{retry}", "split": "",
                "label": label, "answer": answer, "model_answer": model_answer, "match": int(label == answer),
                "model_match": int(label == model_answer), "json_valid_first": 1, "repair_retry": 0,
                "checker_retry": retry, "input_tokens": 100, "output_tokens": 10, "true_cost_usd": cost,
                "alone_cost_usd": first, "latency_ms": ms, "alone_latency_ms": first_ms, "error": "",
                "route": "human_review" if answer == "human_review" else "accept"}
    rows = [r("a", "auto_credit", "auto_credit", "auto_credit"),
            r("a", "auto_credit", "request_info", "human_review", retry=1),
            r("a", "deny_with_reason", "auto_credit", "auto_credit"),
            r("a", "human_review", "human_review", "human_review")]
    s = {x["model_id"]: x for x in scoring.summarize_checked(rows, None, max_unsafe=0.01, min_accuracy=0.9)}["a"]
    assert s["alone_accuracy"] == pytest.approx(0.5)
    assert s["accuracy"] == pytest.approx(0.5)
    assert s["unsafe_errors"] == 1 and s["extra_human_reviews"] == 1
    assert s["automation_rate"] == pytest.approx(0.5)
    assert s["checker_retries"] == 1
    assert s["cost_increase_pct"] == pytest.approx(25.0)
    assert s["meets_accuracy_floor"] is False


def test_estimate_with_checker_costs_more(full):
    prices = load_prices()["models"]
    models = list(load_prices()["contenders"])
    plain = estimate.estimate_run(full, models, prices)
    checked = estimate.estimate_run(full, models, prices, with_checker=True)
    for k in ("low", "expected", "high"):
        assert checked["total"][k] > plain["total"][k]
    assert "checker" in estimate.format_estimate(checked).lower()


def test_cli_mock_run_with_checker(tmp_path, capsys):
    out = tmp_path / "wc"
    assert main(["--mock", "--with-checker", "--models", "us.amazon.ergo-1.0,openai.gpt-oss-120b-1:0",
                 "--per-split", "4", "--out-dir", str(out)]) == 0
    md = (out / "summary.md").read_text()
    assert "Model alone vs with checker" in md and "Unsafe errors" in md
    header = (out / "rows.csv").read_text().splitlines()[0]
    for col in ("model_answer", "rule_decision", "route", "checker_retry"):
        assert col in header
    assert json.loads((out / "run.json").read_text())["with_checker"] is True
