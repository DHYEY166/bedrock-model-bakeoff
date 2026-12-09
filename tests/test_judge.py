import json
import random

from bakeoff.judge import anon_ids, build_judge_prompt, parse_scores, run_judge


class RecordingJudge:
    def __init__(self):
        self.prompts = []

    def converse(self, modelId, messages, system=None, **kwargs):
        text = messages[0]["content"][0]["text"]
        self.prompts.append(text)
        ids = [line.split()[-1] for line in text.splitlines() if line.startswith("### Answer ")]
        scores = [{"id": a, "score": 8, "reason": "ok"} for a in ids]
        return {"output": {"message": {"content": [{"text": json.dumps({"scores": scores})}]}},
                "usage": {"inputTokens": 1000, "outputTokens": 100}}


MODELS = ["us.amazon.ergo-1.0", "openai.gpt-oss-120b-1:0", "mistral.mistral-large-3-675b-instruct"]


def answers_for(task, cases):
    return {(m, task.case_id(c)): f'{{"decision": "auto_credit", "reason": "from {i}"}}'
            for c in cases for i, m in enumerate(MODELS)}


def test_judge_is_blind_to_models_and_labels(task, prices):
    cases = task.cases[:6]
    client = RecordingJudge()
    rows, cost = run_judge(client, task, cases, MODELS, answers_for(task, cases), prices, seed=3)
    for p in client.prompts:
        for m in MODELS:
            assert m not in p
        assert '"label"' not in p
    assert len(rows) == 18 and all(r["judge_score"] == 8.0 for r in rows)
    assert cost is not None and cost > 0


def test_judge_shuffles_order_per_case(task, prices):
    cases = task.cases[:12]
    rows, _ = run_judge(RecordingJudge(), task, cases, MODELS, answers_for(task, cases), prices, seed=1)
    orders = {tuple(r["model_id"] for r in rows if r["case_id"] == task.case_id(c)) for c in cases}
    assert len(orders) > 1  # not the same order every case
    # same seed, same shuffle
    rows2, _ = run_judge(RecordingJudge(), task, cases, MODELS, answers_for(task, cases), prices, seed=1)
    assert [r["model_id"] for r in rows] == [r["model_id"] for r in rows2]


def test_mapping_back_to_models_is_correct(task):
    case = task.cases[0]
    mapping = {"A": MODELS[2], "B": MODELS[0]}
    answers = {(MODELS[2], task.case_id(case)): "answer from two", (MODELS[0], task.case_id(case)): "answer from zero"}
    p = build_judge_prompt(task, case, mapping, answers)
    assert p.index("### Answer A\nanswer from two") < p.index("### Answer B\nanswer from zero")


def test_anon_ids_and_score_parsing():
    assert anon_ids(3) == ["A", "B", "C"]
    assert anon_ids(28)[26:] == ["A2", "B2"]
    assert parse_scores('noise {"scores":[{"id":"A","score":11},{"id":"B","score":"3"}]}') == {"A": 10.0, "B": 3.0}
    assert parse_scores("no json") == {}


def test_unpriced_judge_cost_is_none(task):
    cases = task.cases[:1]
    _, cost = run_judge(RecordingJudge(), task, cases, MODELS, answers_for(task, cases), {}, judge_model="x.judge")
    assert cost is None
