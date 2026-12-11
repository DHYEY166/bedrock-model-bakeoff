"""Run every case of a task through every selected model with the Converse API."""
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from bakeoff import errors
from bakeoff.pricing import cost_usd
from bakeoff.task import build_prompt, parse_reply, select_cases

REPAIR_TEXT = ("That was not a single valid JSON object with an allowed value. "
               "Return ONLY the corrected, valid JSON object. No prose, no code fences.")


@dataclass
class RunConfig:
    max_tokens: int = 8192   # the Amazon Ergo model card recommends 8192 or more
    with_checker: bool = False   # run the policy checker on every answer (policy_check.py)
    retry_mode: str = "facts"    # checker retry message: "facts" (default) does not show the rules' decision, "answer" does
    workers: int = 4         # parallel cases per model
    limit: int | None = None
    per_split: int | None = None   # first N cases of every split (wins over limit)


def text_of(resp):
    """Join the text blocks. Reasoning blocks are ignored."""
    blocks = resp.get("output", {}).get("message", {}).get("content", [])
    return "".join(b["text"] for b in blocks if "text" in b)


def converse_once(client, model_id, system, messages, max_tokens):
    t0 = time.perf_counter()
    resp = client.converse(
        modelId=model_id,
        system=[{"text": system}],
        messages=messages,
        inferenceConfig={"maxTokens": max_tokens},
    )
    wall_ms = (time.perf_counter() - t0) * 1000
    bedrock_ms = resp.get("metrics", {}).get("latencyMs")
    if getattr(client, "simulated", False) and bedrock_ms is not None:
        wall_ms = float(bedrock_ms)  # mock: use the fake timing
    usage = resp.get("usage", {})
    return {
        "text": text_of(resp),
        "input_tokens": int(usage.get("inputTokens", 0)),
        "output_tokens": int(usage.get("outputTokens", 0)),
        "ms": wall_ms,
        "bedrock_ms": bedrock_ms,
        "stop_reason": resp.get("stopReason", ""),
    }


def run_case(client, task, model_id, case, prices, max_tokens):
    """One case, with at most one schema repair retry. Returns (row, final_text, exception)."""
    prompt = build_prompt(task, case)
    messages = [{"role": "user", "content": [{"text": prompt}]}]
    label = task.label_of(case)
    row = {
        "model_id": model_id, "case_id": task.case_id(case), "split": task.split_of(case), "label": label,
        "answer": "INVALID",
        "match": 0, "json_valid_first": 0, "repair_retry": 0, "input_tokens": 0, "output_tokens": 0,
        "first_cost_usd": "", "true_cost_usd": "", "latency_ms": "", "bedrock_latency_ms": "",
        "stop_reason": "", "error": "", "mock": int(getattr(client, "simulated", False)),
    }
    try:
        first = converse_once(client, model_id, task.system, messages, max_tokens)
    except Exception as e:  # noqa: BLE001  one bad call should not stop the run
        row["error"] = "call error: " + errors.short(e)
        return row, "", e

    result, err = parse_reply(task, first["text"])
    row["json_valid_first"] = int(result is not None)
    repair = None
    if result is None:
        retry = messages + [
            {"role": "assistant", "content": [{"text": first["text"] or "(empty)"}]},
            {"role": "user", "content": [{"text": REPAIR_TEXT}]},
        ]
        try:
            repair = converse_once(client, model_id, task.system, retry, max_tokens)
            result, err = parse_reply(task, repair["text"])
        except Exception as e:  # noqa: BLE001
            err = "repair error: " + errors.short(e)

    calls = [first] + ([repair] if repair else [])
    in_tok = sum(c["input_tokens"] for c in calls)
    out_tok = sum(c["output_tokens"] for c in calls)
    first_cost = cost_usd(prices, model_id, first["input_tokens"], first["output_tokens"])
    true_cost = cost_usd(prices, model_id, in_tok, out_tok)
    row.update({
        "answer": str(result[task.answer_field]) if result else "INVALID",
        "repair_retry": int(repair is not None),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "first_cost_usd": "" if first_cost is None else round(first_cost, 8),
        "true_cost_usd": "" if true_cost is None else round(true_cost, 8),
        "latency_ms": round(sum(c["ms"] for c in calls)),
        "bedrock_latency_ms": first["bedrock_ms"] if first["bedrock_ms"] is not None else "",
        "stop_reason": calls[-1]["stop_reason"],
        "error": "" if result else (err or ""),
    })
    row["match"] = int(bool(label) and row["answer"] == label)
    final_text = (repair or first)["text"]
    return row, final_text, None


def run_case_checked(client, task, model_id, case, prices, max_tokens, rules=None, retry_mode="answer"):
    """One case with the policy checker (see policy_check.py). Returns (row, final_text, exception).

    answer is the final decision of the system (model plus checker). model_answer is what the model
    said on its own in the same call. alone_cost_usd and alone_latency_ms cover only the decision call
    and its JSON repair, so the checker retry cost is the difference."""
    from bakeoff import policy_check as pc

    rules = rules or pc.load_rules()
    prompt = pc.build_checked_prompt(task, case)
    messages = [{"role": "user", "content": [{"text": prompt}]}]
    label = task.label_of(case)
    row = {
        "model_id": model_id, "case_id": task.case_id(case), "split": task.split_of(case), "label": label,
        "answer": pc.FALLBACK, "model_answer": "INVALID", "match": 0, "model_match": 0,
        "json_valid_first": 0, "repair_retry": 0, "checker_retry": 0, "revised_answer": "",
        "rule_decision": "", "rule_id": "", "route": "human_review", "facts": "", "quote_problems": "",
        "input_tokens": 0, "output_tokens": 0, "first_cost_usd": "", "alone_cost_usd": "", "true_cost_usd": "",
        "alone_latency_ms": "", "latency_ms": "", "bedrock_latency_ms": "", "stop_reason": "", "error": "",
        "mock": int(getattr(client, "simulated", False)),
    }

    def parse(text):
        result, err = parse_reply(task, text)
        if result is None:
            return None, None, err
        try:
            facts = pc.parse_facts(result.get("facts"))
        except ValueError as e:
            return result, None, "facts: " + str(e)
        return result, facts, None

    try:
        first = converse_once(client, model_id, task.system, messages, max_tokens)
    except Exception as e:  # noqa: BLE001
        row["error"] = "call error: " + errors.short(e)
        return row, "", e
    result, facts, err = parse(first["text"])
    row["json_valid_first"] = int(result is not None and facts is not None)
    calls, repair = [first], None
    last_text = first["text"]
    if facts is None:
        retry = messages + [{"role": "assistant", "content": [{"text": first["text"] or "(empty)"}]},
                            {"role": "user", "content": [{"text": REPAIR_TEXT + " Include the facts key."}]}]
        try:
            repair = converse_once(client, model_id, task.system, retry, max_tokens)
            calls.append(repair)
            last_text = repair["text"]
            result, facts, err = parse(repair["text"])
            messages = retry
        except Exception as e:  # noqa: BLE001
            err = "repair error: " + errors.short(e)
    alone_calls = list(calls)
    if result is not None:
        row["model_answer"] = str(result[task.answer_field])
    if result is not None and facts is not None:
        row["quote_problems"] = "; ".join(pc.verify_quotes(facts, case))
        row["facts"] = pc.facts_json(facts)
        try:
            rule = pc.decide(dict(case, **{k: v["value"] for k, v in facts.items()}), rules)
        except pc.PolicyConfigError as e:
            rule, err = None, "rules could not run: " + str(e)
        if rule is not None:
            row["rule_decision"], row["rule_id"] = rule.decision, rule.rule_id
            if row["model_answer"] == rule.decision:
                row["route"], row["answer"] = "accept", rule.decision
            else:
                row["checker_retry"] = 1
                text = pc.build_retry_prompt(row["model_answer"], rule, facts, pc.data_facts(case, rules),
                                             mode=retry_mode)
                convo = messages + [{"role": "assistant", "content": [{"text": last_text or "(empty)"}]},
                                    {"role": "user", "content": [{"text": text}]}]
                try:
                    again = converse_once(client, model_id, task.system, convo, max_tokens)
                    calls.append(again)
                    last_text = again["text"]
                    revised, _ = parse_reply(task, again["text"])
                    if revised is not None:
                        row["revised_answer"] = str(revised[task.answer_field])
                        if row["revised_answer"] == rule.decision:
                            row["route"], row["answer"] = "accept", rule.decision
                except Exception as e:  # noqa: BLE001
                    err = "checker retry error: " + errors.short(e)
    elif err:
        err = (err or "") + ". Sent to a person."

    in_tok = sum(c["input_tokens"] for c in calls)
    out_tok = sum(c["output_tokens"] for c in calls)
    a_in = sum(c["input_tokens"] for c in alone_calls)
    a_out = sum(c["output_tokens"] for c in alone_calls)
    first_cost = cost_usd(prices, model_id, first["input_tokens"], first["output_tokens"])
    alone_cost = cost_usd(prices, model_id, a_in, a_out)
    true_cost = cost_usd(prices, model_id, in_tok, out_tok)
    row.update({
        "repair_retry": int(repair is not None), "input_tokens": in_tok, "output_tokens": out_tok,
        "first_cost_usd": "" if first_cost is None else round(first_cost, 8),
        "alone_cost_usd": "" if alone_cost is None else round(alone_cost, 8),
        "true_cost_usd": "" if true_cost is None else round(true_cost, 8),
        "alone_latency_ms": round(sum(c["ms"] for c in alone_calls)),
        "latency_ms": round(sum(c["ms"] for c in calls)),
        "bedrock_latency_ms": first["bedrock_ms"] if first["bedrock_ms"] is not None else "",
        "stop_reason": calls[-1]["stop_reason"], "error": err or "",
    })
    row["match"] = int(bool(label) and row["answer"] == label)
    row["model_match"] = int(bool(label) and row["model_answer"] == label)
    return row, last_text, None


def run_bakeoff(client, task, models, prices, cfg=None, progress=None):
    """Run all cases on all models.

    The first case of each model runs alone. If it fails with a model level
    error (AccessDenied, model not found, bad request for this model) the model
    is skipped and kept out of the scores.

    Returns (rows, answers, skipped). answers maps (model_id, case_id) to the
    final reply text. skipped maps model_id to the reason.
    """
    cfg = cfg or RunConfig()
    cases = select_cases(task, cfg.limit, cfg.per_split)
    rows, answers, skipped = [], {}, {}
    if cfg.with_checker:
        from bakeoff import policy_check
        rules = policy_check.load_rules()

        def one(client_, task_, model_id_, case_, prices_, max_tokens_):
            return run_case_checked(client_, task_, model_id_, case_, prices_, max_tokens_, rules, cfg.retry_mode)
    else:
        one = run_case
    total = len(models) * len(cases)
    done = 0

    def report(model_id, row, step=1):
        nonlocal done
        done += step
        if progress:
            progress(done, total, model_id, row)

    for model_id in models:
        row, text, exc = one(client, task, model_id, cases[0], prices, cfg.max_tokens)
        if exc is not None and errors.is_model_level(exc):
            skipped[model_id] = errors.short(exc)
            report(model_id, None, step=len(cases))
            continue
        model_rows = [row]
        answers[(model_id, row["case_id"])] = text
        report(model_id, row)
        with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
            futures = [pool.submit(one, client, task, model_id, c, prices, cfg.max_tokens)
                       for c in cases[1:]]
            for fut in futures:
                r, t, _ = fut.result()
                model_rows.append(r)
                answers[(model_id, r["case_id"])] = t
                report(model_id, r)
        rows.extend(model_rows)
    return rows, answers, skipped


def check_access(client, model_ids):
    """One tiny Converse call per model. Returns {model_id: "ok" or reason}."""
    out = {}
    for mid in model_ids:
        try:
            client.converse(modelId=mid, messages=[{"role": "user", "content": [{"text": "Say OK."}]}],
                            inferenceConfig={"maxTokens": 16})
            out[mid] = "ok"
        except Exception as e:  # noqa: BLE001
            label = "AccessDenied" if errors.is_no_access(e) else errors.error_code(e)
            out[mid] = f"{label}: {e}"[:200]
    return out
