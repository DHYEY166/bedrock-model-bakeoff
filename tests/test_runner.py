from botocore.exceptions import ClientError

from bakeoff.mock import MockRuntime
from bakeoff.runner import RunConfig, check_access, run_bakeoff
from bakeoff.task import build_prompt


def ok_resp(text, i=100, o=20):
    return {"output": {"message": {"content": [{"reasoningContent": {"reasoningText": {"text": "hmm"}}},
                                               {"text": text}]}},
            "usage": {"inputTokens": i, "outputTokens": o}, "metrics": {"latencyMs": 50}, "stopReason": "end_turn"}


class FakeRuntime:
    """Minimal stand in for boto3 bedrock-runtime with scripted replies."""

    def __init__(self, script):
        self.script = script  # model_id -> callable(messages) -> response or raises
        self.calls = []

    def converse(self, modelId, messages, **kwargs):
        self.calls.append((modelId, messages, kwargs))
        return self.script[modelId](messages)


def denied(_):
    raise ClientError({"Error": {"Code": "AccessDeniedException", "Message": "You don't have access"}}, "Converse")


def test_access_denied_model_is_skipped_after_one_call(task, prices):
    client = FakeRuntime({"anthropic.x": denied,
                          "openai.gpt-oss-120b-1:0": lambda m: ok_resp('{"decision": "auto_credit"}')})
    rows, answers, skipped = run_bakeoff(client, task, ["anthropic.x", "openai.gpt-oss-120b-1:0"], prices,
                                         RunConfig(limit=3, workers=2))
    assert list(skipped) == ["anthropic.x"]
    assert "AccessDenied" in skipped["anthropic.x"]
    assert sum(1 for c in client.calls if c[0] == "anthropic.x") == 1
    assert {r["model_id"] for r in rows} == {"openai.gpt-oss-120b-1:0"}
    assert len(rows) == 3


def test_label_never_sent_and_max_tokens_passed(task, prices):
    client = FakeRuntime({"m": lambda m: ok_resp('{"decision": "human_review"}')})
    run_bakeoff(client, task, ["m"], prices, RunConfig(limit=2, max_tokens=8192))
    for _, messages, kwargs in client.calls:
        text = messages[0]["content"][0]["text"]
        assert '"label"' not in text
        assert kwargs["inferenceConfig"]["maxTokens"] == 8192


def test_repair_retry_counts_toward_true_cost(task, prices):
    def broken_then_fixed(messages):
        if len(messages) == 1:
            return ok_resp("Sure! {decision: auto_credit", 1000, 100)
        return ok_resp('{"decision": "auto_credit"}', 1200, 50)

    client = FakeRuntime({"us.amazon.ergo-1.0": broken_then_fixed})
    rows, _, _ = run_bakeoff(client, task, ["us.amazon.ergo-1.0"], prices, RunConfig(limit=1))
    r = rows[0]
    assert r["json_valid_first"] == 0 and r["repair_retry"] == 1 and r["answer"] == "auto_credit"
    assert r["input_tokens"] == 2200 and r["output_tokens"] == 150
    assert r["true_cost_usd"] > r["first_cost_usd"]
    assert r["true_cost_usd"] == round((2200 * 1.1 + 150 * 3.3) / 1e6, 8)


def test_unknown_price_is_blank_not_zero(task, prices):
    client = FakeRuntime({"cohere.x": lambda m: ok_resp('{"decision": "auto_credit"}')})
    rows, _, _ = run_bakeoff(client, task, ["cohere.x"], prices, RunConfig(limit=1))
    assert rows[0]["true_cost_usd"] == ""


def test_mid_run_error_is_recorded_not_fatal(task, prices):
    count = {"n": 0}

    def flaky(messages):
        count["n"] += 1
        if count["n"] == 2:
            raise ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "Converse")
        return ok_resp('{"decision": "auto_credit"}')

    client = FakeRuntime({"m": flaky})
    rows, _, skipped = run_bakeoff(client, task, ["m"], prices, RunConfig(limit=3, workers=1))
    assert not skipped and len(rows) == 3
    assert sum(1 for r in rows if r["error"].startswith("call error")) == 1


def test_mock_runtime_is_repeatable_and_denies_anthropic(task, prices):
    key = {build_prompt(task, c): task.label_of(c) for c in task.cases[:5]}
    a = run_bakeoff(MockRuntime(key, task.labels), task, ["us.amazon.ergo-1.0"], prices, RunConfig(limit=5))[0]
    b = run_bakeoff(MockRuntime(key, task.labels), task, ["us.amazon.ergo-1.0"], prices, RunConfig(limit=5))[0]
    assert [r["answer"] for r in a] == [r["answer"] for r in b]
    res = check_access(MockRuntime(), ["us.anthropic.claude-3-5-haiku-20241022-v1:0", "openai.gpt-oss-120b-1:0"])
    assert res["openai.gpt-oss-120b-1:0"] == "ok"
    assert res["us.anthropic.claude-3-5-haiku-20241022-v1:0"].startswith("AccessDenied")
