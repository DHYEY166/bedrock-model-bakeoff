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
