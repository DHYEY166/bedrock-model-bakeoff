"""Turn per case rows into one summary row per model, a composite score and a verdict.

Composite score (default weights, the same split as Model Grand Prix):
  0.6 correctness + 0.2 cost + 0.2 latency
  correctness = exact match accuracy (0 to 1), or judge average / 10
  cost        = cheapest true cost / this model's true cost
  latency     = fastest p50 / this model's p50
A term is used only when every ranked model has it. If a term is missing for any
model (for example a model with no price), that term is dropped for all models and
the remaining weights are scaled to add up to 1. This keeps the ranking fair.
"""
import math
import statistics
from collections import Counter, defaultdict

from bakeoff.pricing import NO_PRICE, cost_usd

DEFAULT_WEIGHTS = {"correctness": 0.6, "cost": 0.2, "latency": 0.2}

# Accuracy floor for the ship pick. A model under this exact match accuracy can be
# cheap and fast and still win the composite, so it is listed but never picked to ship.
DEFAULT_MIN_ACCURACY = 0.90


def percentile(values, p):
    """Nearest rank percentile. Returns None for an empty list."""
    vals = sorted(values)
    if not vals:
        return None
    k = max(1, math.ceil(p / 100 * len(vals)))
    return vals[k - 1]


def _num(v):
    return v not in ("", None)


def summarize(rows, judge_rows=(), prices=None, correctness="accuracy", weights=None,
              min_accuracy=DEFAULT_MIN_ACCURACY):
    """Returns (summary rows sorted best first, notes, weights actually used)."""
    weights = dict(weights or DEFAULT_WEIGHTS)
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model_id"]].append(r)
    judge = defaultdict(list)
    for j in judge_rows:
        if _num(j.get("judge_score")):
            judge[j["model_id"]].append(float(j["judge_score"]))

    split_names = splits_in(rows)
    out = []
    for model_id, rs in by_model.items():
        labeled = [r for r in rs if r.get("label")]
        answered = [r for r in rs if not str(r.get("error", "")).startswith("call error")]
        lat = [float(r["latency_ms"]) for r in answered if _num(r.get("latency_ms"))]
        acc = sum(int(r["match"]) for r in labeled) / len(labeled) if labeled else None
        # Cost: known only when the model is in the price file. Recomputed from tokens
        # so a price added after the run is picked up by --score-only.
        if prices is not None:
            priced = model_id in prices
            cost = sum(cost_usd(prices, model_id, int(r["input_tokens"]), int(r["output_tokens"])) or 0
                       for r in rs) if priced else None
        else:
            priced = all(_num(r.get("true_cost_usd")) for r in rs)
            cost = sum(float(r["true_cost_usd"]) for r in rs) if priced else None
        j = judge.get(model_id)
        out.append({
            "model_id": model_id,
            "cases": len(rs),
            "labeled_cases": len(labeled),
            "accuracy": round(acc, 4) if acc is not None else "",
            "judge_avg_0_10": round(statistics.mean(j), 2) if j else "",
            "json_valid_first_rate": round(sum(int(r["json_valid_first"]) for r in rs) / len(rs), 4),
            "repair_retries": sum(int(r["repair_retry"]) for r in rs),
            "invalid_answers": sum(1 for r in rs if r["answer"] == "INVALID"),
            "failed_calls": len(rs) - len(answered),
            "input_tokens": sum(int(r["input_tokens"]) for r in rs),
            "output_tokens": sum(int(r["output_tokens"]) for r in rs),
            "true_cost_usd": round(cost, 6) if cost is not None else NO_PRICE,
            "cost_per_1k_cases_usd": round(cost / len(rs) * 1000, 4) if cost is not None and rs else NO_PRICE,
            "latency_p50_ms": round(percentile(lat, 50)) if lat else "",
            "latency_p95_ms": round(percentile(lat, 95)) if lat else "",
        })
        for name in split_names:
            part = [r for r in labeled if r.get("split") == name]
            out[-1][f"cases_{name}"] = sum(1 for r in rs if r.get("split") == name)
            out[-1][f"accuracy_{name}"] = round(sum(int(r["match"]) for r in part) / len(part), 4) if part else ""

    def corr(s):
        if correctness == "judge":
            return s["judge_avg_0_10"] / 10 if _num(s["judge_avg_0_10"]) else None
        return s["accuracy"] if _num(s["accuracy"]) else None

    def has_cost(s):
        return s["true_cost_usd"] != NO_PRICE and float(s["true_cost_usd"]) > 0

    ranked = [s for s in out if _num(s["latency_p50_ms"])]
    notes = []
    use = {
        "correctness": bool(ranked) and all(corr(s) is not None for s in ranked),
        "cost": bool(ranked) and all(has_cost(s) for s in ranked),
        "latency": bool(ranked),
    }
    if ranked and not use["correctness"]:
        notes.append("Correctness left out of the composite: "
                     + ("no judge scores for every model." if correctness == "judge"
                        else "the data has no labels. Run with the judge and --correctness judge."))
    if ranked and not use["cost"]:
        missing = [s["model_id"] for s in ranked if not has_cost(s)]
        notes.append("Cost left out of the composite because no price is listed for: "
                     + ", ".join(missing) + ". Add the prices to prices.json and run --score-only.")
    total = sum(w for k, w in weights.items() if use.get(k))
    used = {k: (round(w / total, 4) if use.get(k) and total else 0.0) for k, w in weights.items()}

    if ranked and total:
        min_cost = min(float(s["true_cost_usd"]) for s in ranked) if use["cost"] else None
        min_lat = min(float(s["latency_p50_ms"]) for s in ranked)
        for s in out:
            if s not in ranked:
                s["composite"] = ""
                continue
            score = 0.0
            if use["correctness"]:
                score += used["correctness"] * corr(s)
            if use["cost"]:
                score += used["cost"] * (min_cost / float(s["true_cost_usd"]))
            if use["latency"]:
                score += used["latency"] * (min_lat / max(1.0, float(s["latency_p50_ms"])))
            s["composite"] = round(score, 4)
    else:
        for s in out:
            s["composite"] = ""
    for s in out:
        s["correctness_source"] = correctness
    out.sort(key=lambda s: (s["composite"] == "", -(s["composite"] or 0), s["model_id"]))
    apply_accuracy_floor(out, min_accuracy)
    return out, notes, used


def floor_percent(min_accuracy):
    """0.9 -> '90%', 0.855 -> '85.5%'."""
    text = f"{float(min_accuracy) * 100:.1f}"
    return (text[:-2] if text.endswith(".0") else text) + "%"


def meets_floor(accuracy, min_accuracy):
    """True when the exact match accuracy reaches the floor. No accuracy (no labels) is not held back."""
    if not _num(accuracy):
        return True
    return float(accuracy) + 1e-9 >= float(min_accuracy)


def apply_accuracy_floor(summary, min_accuracy=DEFAULT_MIN_ACCURACY):
    """Mark each summary row with the floor, then put models that pass first (by composite),
    then models that fail (by composite). Changes the rows in place and returns them."""
    for s in summary:
        s["meets_accuracy_floor"] = meets_floor(s.get("accuracy"), min_accuracy)
        s["min_accuracy_used"] = float(min_accuracy)
    summary.sort(key=lambda s: (not s["meets_accuracy_floor"], not _num(s.get("composite")),
                                -(float(s["composite"]) if _num(s.get("composite")) else 0), s["model_id"]))
    return summary


def floor_of(summary, default=DEFAULT_MIN_ACCURACY):
    for s in summary:
        if _num(s.get("min_accuracy_used")):
            return float(s["min_accuracy_used"])
    return default


def below_floor(s):
    """Works for rows from summarize and for rows read back from summary.csv."""
    v = s.get("meets_accuracy_floor")
    if isinstance(v, str):
        return v.strip().lower() == "false"
    if v is None or v == "":
        return not meets_floor(s.get("accuracy"), floor_of([s]))
    return not bool(v)


def splits_in(rows):
    """Split names in the order they first appear in the rows. Empty when rows have no split."""
    seen = []
    for r in rows:
        s = r.get("split") or ""
        if s and s not in seen:
            seen.append(s)
    return seen


def summarize_by_split(rows, prices=None):
    """One row per model and split: cases, accuracy, JSON validity, cost and p50 latency."""
    names = splits_in(rows)
    out = []
    for name in names:
        by_model = defaultdict(list)
        for r in rows:
            if r.get("split") == name:
                by_model[r["model_id"]].append(r)
        for model_id, rs in by_model.items():
            labeled = [r for r in rs if r.get("label")]
            lat = [float(r["latency_ms"]) for r in rs
                   if _num(r.get("latency_ms")) and not str(r.get("error", "")).startswith("call error")]
            if prices is not None:
                cost = (sum(cost_usd(prices, model_id, int(r["input_tokens"]), int(r["output_tokens"])) or 0
                            for r in rs) if model_id in prices else None)
            else:
                cost = sum(float(r["true_cost_usd"]) for r in rs) if all(_num(r.get("true_cost_usd")) for r in rs) else None
            out.append({
                "split": name, "model_id": model_id, "cases": len(rs), "labeled_cases": len(labeled),
                "accuracy": round(sum(int(r["match"]) for r in labeled) / len(labeled), 4) if labeled else "",
                "json_valid_first_rate": round(sum(int(r["json_valid_first"]) for r in rs) / len(rs), 4),
                "invalid_answers": sum(1 for r in rs if r["answer"] == "INVALID"),
                "true_cost_usd": round(cost, 6) if cost is not None else NO_PRICE,
                "latency_p50_ms": round(percentile(lat, 50)) if lat else "",
            })
    return out


def _facts(best):
    facts = []
    if _num(best["accuracy"]):
        facts.append(f"accuracy {float(best['accuracy']) * 100:.1f}%")
    if _num(best["judge_avg_0_10"]):
        facts.append(f"judge {best['judge_avg_0_10']}/10")
    if best["true_cost_usd"] != NO_PRICE:
        facts.append("true cost $" f"{best['true_cost_usd']} for {best['cases']} cases")
    if _num(best.get("latency_p50_ms")):
        facts.append(f"p50 {best['latency_p50_ms']} ms")
    text_facts = ", ".join(facts)
    return text_facts[0].upper() + text_facts[1:] + "." if text_facts else ""


def verdict(summary, mock=False, min_accuracy=None):
    ranked = [s for s in summary if _num(s.get("composite"))]
    if not ranked:
        return "No verdict: no model produced scorable results."
    floor = float(min_accuracy) if min_accuracy is not None else floor_of(summary)
    pct = floor_percent(floor)
    passing = [s for s in ranked if meets_floor(s.get("accuracy"), floor)]
    if not passing:
        with_acc = [s for s in ranked if _num(s.get("accuracy"))]
        top = max(with_acc, key=lambda s: float(s["accuracy"])) if with_acc else ranked[0]
        facts = _facts(top)
        facts = facts[0].lower() + facts[1:] if facts else "no accuracy"
        text = (f"No model meets the {pct} accuracy bar. Nothing is picked to ship. "
                f"The most accurate model is {top['model_id']}: {facts} "
                f"Improve the prompt or the task, or lower --min-accuracy if the bar is too strict.")
        return ("MOCK: " + text) if mock else text
    best = passing[0]
    parts = [f"Ship: {best['model_id']} (composite {best['composite']}).", _facts(best)]
    if floor > 0:
        skipped = [s for s in ranked if not meets_floor(s.get("accuracy"), floor)]
        ahead = [s for s in skipped if float(s["composite"]) > float(best["composite"])]
        note = f"Only models with at least {pct} exact match accuracy can be picked."
        if ahead:
            note += (" Left out for being below the floor: "
                     + ", ".join(f"{s['model_id']} ({float(s['accuracy']) * 100:.1f}%)" for s in ahead) + ".")
        parts.append(note)
    if len(passing) > 1 and float(best["composite"]) - float(passing[1]["composite"]) < 0.02:
        parts.append(f"Close call: {passing[1]['model_id']} is within 0.02. Run more cases before deciding.")
    text = " ".join(p for p in parts if p)
    return ("MOCK: " + text) if mock else text


def confusions(rows, top=5):
    """Most common (label, answer) mistakes across all models."""
    c = Counter((r["label"], r["answer"]) for r in rows if r.get("label") and r["answer"] != r["label"])
    return c.most_common(top)


# ---------------------------------------------------------------- with checker
DEFAULT_MAX_UNSAFE = 0.01


def _pct_increase(new, old):
    return round((new - old) / old * 100, 1) if old else ""


def summarize_checked(rows, prices=None, weights=None, min_accuracy=DEFAULT_MIN_ACCURACY,
                      max_unsafe=DEFAULT_MAX_UNSAFE):
    """Summary rows for a --with-checker run.

    accuracy is the final accuracy after the checker. The safety numbers:
      unsafe_errors        final decision is wrong and is not human_review
      extra_human_reviews  sent to a person although the label is not human_review
      automation_rate      share of cases not sent to a person
    Floor rule: a model can be picked only when its unsafe error rate is at most max_unsafe AND it
    automates, with the right decision, at least min_accuracy of the cases a person does not need to
    see (the cases whose label is not human_review)."""
    summary, notes, used = summarize(rows, (), prices, "accuracy", weights, 0.0)
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model_id"]].append(r)
    for s in summary:
        rs = [r for r in by_model[s["model_id"]] if r.get("label")]
        n = len(rs) or 1
        unsafe = sum(1 for r in rs if r["answer"] != r["label"] and r["answer"] != "human_review")
        extra = sum(1 for r in rs if r["answer"] == "human_review" and r["label"] != "human_review")
        automatable = [r for r in rs if r["label"] != "human_review"]
        auto_right = sum(1 for r in automatable if r["answer"] == r["label"])
        alone_cost = sum(float(r["alone_cost_usd"]) for r in by_model[s["model_id"]] if _num(r.get("alone_cost_usd")))
        total_cost = sum(float(r["true_cost_usd"]) for r in by_model[s["model_id"]] if _num(r.get("true_cost_usd")))
        alone_lat = [float(r["alone_latency_ms"]) for r in by_model[s["model_id"]] if _num(r.get("alone_latency_ms"))]
        lat = [float(r["latency_ms"]) for r in by_model[s["model_id"]] if _num(r.get("latency_ms"))]
        s.update({
            "alone_accuracy": round(sum(int(r.get("model_match") or 0) for r in rs) / n, 4) if rs else "",
            "agrees_rules_first": round(sum(1 for r in rs if r.get("rule_decision")
                                            and r.get("model_answer") == r.get("rule_decision")) / n, 4) if rs else "",
            "unsafe_errors": unsafe, "unsafe_error_rate": round(unsafe / n, 4),
            "extra_human_reviews": extra, "automation_rate": round(sum(1 for r in rs if r["answer"] != "human_review") / n, 4),
            "automation_coverage": round(auto_right / len(automatable), 4) if automatable else "",
            "checker_retries": sum(int(r.get("checker_retry") or 0) for r in by_model[s["model_id"]]),
            "alone_cost_usd": round(alone_cost, 6),
            "cost_increase_pct": _pct_increase(total_cost, alone_cost),
            "alone_latency_p50_ms": round(percentile(alone_lat, 50)) if alone_lat else "",
            "latency_increase_pct": _pct_increase(percentile(lat, 50) or 0, percentile(alone_lat, 50) or 0)
            if lat and alone_lat else "",
            "max_unsafe_used": max_unsafe, "with_checker": True,
        })
    for s in summary:
        cov = s["automation_coverage"]
        s["meets_accuracy_floor"] = (s["unsafe_error_rate"] <= max_unsafe + 1e-9
                                     and (cov == "" or float(cov) + 1e-9 >= float(min_accuracy)))
        s["min_accuracy_used"] = float(min_accuracy)
    summary.sort(key=lambda s: (not s["meets_accuracy_floor"], not _num(s.get("composite")),
                                -(float(s["composite"]) if _num(s.get("composite")) else 0), s["model_id"]))
    add_checker_reasons(summary)
    return summary, notes, used


def verdict_checked(summary, mock=False):
    ranked = [s for s in summary if _num(s.get("composite"))]
    if not ranked:
        return "No verdict: no model produced scorable results."
    passing = [s for s in ranked if s.get("meets_accuracy_floor")]
    cap = floor_percent(ranked[0].get("max_unsafe_used", DEFAULT_MAX_UNSAFE))
    bar = floor_percent(ranked[0].get("min_accuracy_used", DEFAULT_MIN_ACCURACY))
    if not passing:
        text = (f"With the checker, no model meets the bar (unsafe errors at most {cap} and at least {bar} of "
                "the cases a person does not need handled automatically and right). Nothing is picked to ship.")
    else:
        b = passing[0]
        text = (f"Ship with the checker: {b['model_id']} (composite {b['composite']}). Final accuracy "
                f"{float(b['accuracy']) * 100:.1f}% (alone {float(b['alone_accuracy']) * 100:.1f}%), "
                f"{b['unsafe_errors']} unsafe errors, {b['extra_human_reviews']} extra human reviews, "
                f"automation {float(b['automation_rate']) * 100:.1f}%.")
    return ("MOCK: " + text) if mock else text


def checker_fail_reason(s, min_accuracy=DEFAULT_MIN_ACCURACY, max_unsafe=DEFAULT_MAX_UNSAFE):
    """Why a model fails the checker pick rule: its unsafe errors, the automatic-right share, or both."""
    if not below_floor(s):
        return "ok"
    reasons = []
    n = int(float(s.get("unsafe_errors") or 0))
    rate = s.get("unsafe_error_rate")
    over = (float(rate) > float(max_unsafe) + 1e-9) if rate not in ("", None) else n > 0
    if n > 0 and over:
        reasons.append(f"{n} unsafe error" + ("" if n == 1 else "s"))
    cov = s.get("automation_coverage")
    if cov not in ("", None) and float(cov) + 1e-9 < float(min_accuracy):
        reasons.append(f"below {floor_percent(min_accuracy)} automatic-right")
    return ", ".join(reasons) or "does not meet the checker pick rule"


def add_checker_reasons(summary):
    for s in summary:
        s["floor_reason"] = checker_fail_reason(s, float(s.get("min_accuracy_used") or DEFAULT_MIN_ACCURACY),
                                                float(s.get("max_unsafe_used") or DEFAULT_MAX_UNSAFE))
    return summary
