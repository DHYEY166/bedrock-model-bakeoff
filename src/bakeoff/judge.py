"""Blind judge: one model scores every contender's answer from 0 to 10.

For each case the answers are shuffled and labeled A, B, C... The judge sees the
policy, the case (without the label) and the anonymous answers. It never sees
model names or the expected answer.
"""
import json
import random
import string

from bakeoff import errors
from bakeoff.pricing import cost_usd
from bakeoff.runner import text_of

DEFAULT_JUDGE = "us.amazon.nova-2-lite-v1:0"

JUDGE_SYSTEM = (
    "You are a strict, impartial grader. Score each anonymous answer from 0 to 10 on how well "
    "its decision and reason follow the policy for this case (10 = fully correct and well explained). "
    "Ignore style and length. A broken or empty answer scores 0. "
    'Reply with ONLY JSON: {"scores":[{"id":"A","score":7,"reason":"max 15 words"}]}'
)


def anon_ids(n):
    letters = string.ascii_uppercase
    return [letters[i % 26] + (str(i // 26 + 1) if i >= 26 else "") for i in range(n)]


def build_judge_prompt(task, case, mapping, answers):
    blocks = []
    for anon, model_id in mapping.items():
        reply = answers.get((model_id, task.case_id(case)), "") or "(no answer)"
        blocks.append(f"### Answer {anon}\n{reply[:3000]}")
    return (f"POLICY:\n{task.policy.strip()}\n\n{task.case_title} (JSON):\n"
            f"{json.dumps(task.model_input(case))}\n\n" + "\n\n".join(blocks))


def parse_scores(text):
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text or ""):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("scores"), list):
            out = {}
            for s in obj["scores"]:
                try:
                    out[str(s["id"])] = max(0.0, min(10.0, float(s["score"])))
                except (KeyError, TypeError, ValueError):
                    continue
            return out
    return {}


def run_judge(client, task, cases, models, answers, prices, judge_model=DEFAULT_JUDGE, seed=7,
              max_tokens=2048, progress=None):
    """Returns (judge rows, total judge cost in USD or None when the judge has no price)."""
    rng = random.Random(seed)
    rows, total_cost, cost_known = [], 0.0, judge_model in prices
    for i, case in enumerate(cases, 1):
        order = list(models)
        rng.shuffle(order)
        mapping = dict(zip(anon_ids(len(order)), order))
        prompt = build_judge_prompt(task, case, mapping, answers)
        scores, err, call_cost = {}, "", None
        try:
            resp = client.converse(modelId=judge_model, system=[{"text": JUDGE_SYSTEM}],
                                   messages=[{"role": "user", "content": [{"text": prompt}]}],
                                   inferenceConfig={"maxTokens": max_tokens})
            scores = parse_scores(text_of(resp))
            if not scores:
                err = "judge reply had no scores"
            usage = resp.get("usage", {})
            call_cost = cost_usd(prices, judge_model, usage.get("inputTokens", 0), usage.get("outputTokens", 0))
            total_cost += call_cost or 0.0
        except Exception as e:  # noqa: BLE001
            err = errors.short(e)
        for anon, model_id in mapping.items():
            rows.append({
                "case_id": task.case_id(case), "anon_id": anon, "model_id": model_id,
                "judge_score": scores.get(anon, ""), "judge_model": judge_model,
                "judge_call_cost_usd": "" if call_cost is None else round(call_cost, 8),
                "error": err,
            })
        if progress:
            progress(i, len(cases))
    return rows, (round(total_cost, 6) if cost_known else None)
