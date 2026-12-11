"""Estimate what a run will cost before it starts.

The numbers come from three things: the real prompt text of every case, the list prices in
prices.json, and a few ASSUMPTIONS about how many tokens a reply uses. The assumptions are
guesses, not measurements, so the result is given as a low, an expected and a high figure.
Check the real cost in Cost Explorer after a small run and change the assumptions if needed.
"""
from dataclasses import dataclass

from bakeoff import judge as judge_mod
from bakeoff.task import build_prompt, select_cases


@dataclass(frozen=True)
class Assumptions:
    chars_per_token: float = 3.0                   # input text length divided by this gives input tokens
    output_tokens: tuple = (400, 900, 2500)        # reply tokens per call: low, expected, high (reasoning included)
    retry_rate: tuple = (0.0, 0.05, 0.15)          # share of calls that need one repair retry
    judge_answer_tokens: tuple = (100, 200, 750)   # tokens of each anonymous answer shown to the judge
    judge_output_tokens_per_answer: tuple = (30, 60, 120)
    # --with-checker: the facts with quotes add reply tokens, and some answers get one checker retry.
    checker_extra_output_tokens: tuple = (60, 120, 250)
    checker_retry_rate: tuple = (0.05, 0.20, 0.50)    # share of cases where the model and the rules disagree
    checker_retry_prompt_tokens: int = 300            # the retry message with the rule result and facts


SCENARIOS = ("low", "expected", "high")


def _cost(prices, model_id, in_tok, out_tok):
    p = prices.get(model_id)
    if not p:
        return None
    return (in_tok * float(p["input"]) + out_tok * float(p["output"])) / 1_000_000


def estimate_run(task, models, prices, limit=None, per_split=None, judge=False,
                 judge_model=judge_mod.DEFAULT_JUDGE, assumptions=None, with_checker=False):
    """Returns a dict with per model costs, the judge cost, the total and the unpriced models."""
    a = assumptions or Assumptions()
    cases = select_cases(task, limit, per_split)
    n = len(cases)
    if with_checker:
        from bakeoff.policy_check import build_checked_prompt
        texts = [len(task.system) + len(build_checked_prompt(task, c)) for c in cases]
    else:
        texts = [len(task.system) + len(build_prompt(task, c)) for c in cases]
    in_per_call = (sum(texts) / n) / a.chars_per_token if n else 0.0

    out = {"models": [], "judge": None, "unpriced": [], "cases": n, "assumptions": a, "with_checker": with_checker}
    totals = dict.fromkeys(SCENARIOS, 0.0)
    for mid in models:
        entry = {"model_id": mid, "calls": n, "input_tokens_per_call": in_per_call, "priced": mid in prices}
        for i, name in enumerate(SCENARIOS):
            reply = a.output_tokens[i] + (a.checker_extra_output_tokens[i] if with_checker else 0)
            c = _cost(prices, mid, in_per_call, reply)
            if c is not None and with_checker:
                retry = _cost(prices, mid, in_per_call + reply + a.checker_retry_prompt_tokens, a.output_tokens[i])
                c = c * (1 + a.retry_rate[i]) + a.checker_retry_rate[i] * retry
                entry["cost_" + name] = n * c
            else:
                entry["cost_" + name] = None if c is None else n * c * (1 + a.retry_rate[i])
        out["models"].append(entry)
        if entry["priced"]:
            for name in SCENARIOS:
                totals[name] += entry["cost_" + name]
        else:
            out["unpriced"].append(mid)

    if judge:
        base = len(judge_mod.JUDGE_SYSTEM) + len(task.policy) + 40
        j = {"model_id": judge_model, "calls": n, "priced": judge_model in prices}
        for i, name in enumerate(SCENARIOS):
            case_chars = sum(len(build_prompt(task, c)) - len(task.policy) for c in cases) / max(1, n)
            in_tok = (base + case_chars) / a.chars_per_token + len(models) * a.judge_answer_tokens[i]
            out_tok = 30 + len(models) * a.judge_output_tokens_per_answer[i]
            c = _cost(prices, judge_model, in_tok, out_tok)
            j["cost_" + name] = None if c is None else n * c
        out["judge"] = j
        if j["priced"]:
            for name in SCENARIOS:
                totals[name] += j["cost_" + name]
        else:
            out["unpriced"].append(judge_model)
    out["total"] = totals
    return out


def format_estimate(est):
    a = est["assumptions"]
    lines = [f"Cost estimate: {est['cases']} cases x {len(est['models'])} models"
             + (" + blind judge" if est["judge"] else "")
             + (" with the policy checker" if est.get("with_checker") else "") + ", list prices, us-east-1 Standard.", ""]
    lines.append(f"  {'model':<44} {'calls':>5} {'low':>9} {'expected':>9} {'high':>9}")
    for m in est["models"] + ([est["judge"]] if est["judge"] else []):
        label = m["model_id"] + (" (judge)" if m is est["judge"] else "")
        if m["priced"]:
            lines.append(f"  {label:<44} {m['calls']:>5} {m['cost_low']:>9.4f} {m['cost_expected']:>9.4f} "
                         f"{m['cost_high']:>9.4f}")
        else:
            lines.append(f"  {label:<44} {m['calls']:>5} {'no price in prices.json':>29}")
    t = est["total"]
    lines += ["", f"  Total (USD): low {t['low']:.2f}, expected {t['expected']:.2f}, high {t['high']:.2f}"]
    if est["unpriced"]:
        lines.append("  Not counted (no price): " + ", ".join(est["unpriced"]))
    lines += ["",
              "  Assumptions (guesses, not measurements): "
              f"{a.chars_per_token} characters per input token; reply tokens per call {a.output_tokens[0]} / "
              f"{a.output_tokens[1]} / {a.output_tokens[2]} (low / expected / high), reasoning included; "
              f"{int(a.retry_rate[1] * 100)}% to {int(a.retry_rate[2] * 100)}% of calls repeated once after a bad "
              "JSON reply. Check Cost Explorer after a small run."]
    if est.get("with_checker"):
        lines.append(f"  Checker assumptions: {a.checker_extra_output_tokens[1]} more reply tokens for the facts, "
                     f"{int(a.checker_retry_rate[0] * 100)}% / {int(a.checker_retry_rate[1] * 100)}% / "
                     f"{int(a.checker_retry_rate[2] * 100)}% of cases get one checker retry (low / expected / high).")
    return "\n".join(lines)
