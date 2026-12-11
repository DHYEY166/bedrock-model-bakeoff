"""Helpers for the interactive results view and the live run feed.

Nothing here needs Streamlit, and nothing here calls a model. The what-if view uses
scoring.summarize, the same code as the CLI, so there is one source of truth.
"""
import json
import time
from collections import Counter, defaultdict
from dataclasses import replace

from bakeoff import scoring
from bakeoff import results as R
from bakeoff.pricing import cost_usd


def _f(v, default=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def run_settings(r):
    """The weights, accuracy floor and correctness source the run was scored with."""
    run = r.run or {}
    w = run.get("weights_requested") or scoring.DEFAULT_WEIGHTS
    weights = {k: float(w.get(k, 0.0)) for k in ("correctness", "cost", "latency")}
    return {"weights": weights, "min_accuracy": float(r.min_accuracy),
            "correctness": run.get("correctness") or "accuracy"}


def is_run_settings(r, weights, min_accuracy, correctness):
    s = run_settings(r)
    w = weights or s["weights"]
    same_w = all(abs(float(w.get(k, 0)) - s["weights"][k]) < 1e-9 for k in s["weights"])
    return same_w and abs(float(min_accuracy) - s["min_accuracy"]) < 1e-9 and correctness == s["correctness"]


def what_if(r, weights=None, min_accuracy=None, correctness=None):
    """A copy of the results scored again from the saved rows with other settings. No model calls."""
    s = run_settings(r)
    weights = dict(weights) if weights else s["weights"]
    if sum(float(v) for v in weights.values()) <= 0:
        raise ValueError("at least one weight must be above 0")
    floor = s["min_accuracy"] if min_accuracy is None else float(min_accuracy)
    corr = correctness or s["correctness"]
    if (r.run or {}).get("with_checker"):
        cap = float((r.run or {}).get("max_unsafe") or scoring.DEFAULT_MAX_UNSAFE)
        summary, notes, _ = scoring.summarize_checked(r.rows, R._price_models(), weights, floor, cap)
        summary = R._normalize(summary)
    else:
        summary, notes, _ = scoring.summarize(r.rows, r.judge_rows, R._price_models(), corr, weights, floor)
        summary = R._normalize(summary)
        scoring.apply_accuracy_floor(summary, floor)
    return replace(r, summary=summary, notes=notes, min_accuracy=floor)


def _rows_of(r, model_id):
    return [x for x in r.rows if x["model_id"] == model_id]


def _case_cost(x):
    c = cost_usd(R._price_models(), x["model_id"], int(x["input_tokens"]), int(x["output_tokens"]))
    return c if c is not None else _f(x.get("true_cost_usd"), 0.0)


def model_detail(r, model_id, top=5):
    """Per split accuracy, mistakes, and the slowest and most expensive cases of one model."""
    rows = _rows_of(r, model_id)
    splits = {}
    for name in r.splits:
        part = [x for x in rows if x.get("split") == name and x.get("label")]
        splits[name] = sum(int(x["match"]) for x in part) / len(part) if part else None
    labeled = [x for x in rows if x.get("label")]
    mistakes = Counter((x["label"], x["answer"]) for x in labeled if x["answer"] != x["label"])

    def brief(x):
        return {"case_id": x["case_id"], "split": x.get("split", ""), "label": x.get("label", ""),
                "answer": x["answer"], "match": bool(int(x["match"])), "latency_ms": _f(x.get("latency_ms"), 0.0),
                "cost_usd": _case_cost(x)}

    briefs = [brief(x) for x in rows]
    return {
        "model_id": model_id, "name": R.display_name(model_id), "cases": len(rows),
        "accuracy": sum(int(x["match"]) for x in labeled) / len(labeled) if labeled else None,
        "splits": splits,
        "mistakes": [{"label": k[0], "answer": k[1], "count": n} for k, n in mistakes.most_common()],
        "slowest": sorted(briefs, key=lambda b: -b["latency_ms"])[:top],
        "costliest": sorted(briefs, key=lambda b: -b["cost_usd"])[:top],
    }


def confusion(r, model_id=None):
    """Every (label, answer) pair with its count, for all models or one."""
    rows = [x for x in r.rows if x.get("label") and (model_id is None or x["model_id"] == model_id)]
    c = Counter((x["label"], x["answer"]) for x in rows)
    return [{"label": k[0], "answer": k[1], "count": n, "correct": k[0] == k[1]}
            for k, n in sorted(c.items())]


def cases_in_cell(r, label, answer, model_id=None):
    return sorted({x["case_id"] for x in r.rows if x.get("label") == label and x["answer"] == answer
                   and (model_id is None or x["model_id"] == model_id)})


def head_to_head(r, a, b):
    """Agreement between two models and the cases where they answer differently."""
    ra = {x["case_id"]: x for x in _rows_of(r, a)}
    rb = {x["case_id"]: x for x in _rows_of(r, b)}
    common = [c for c in ra if c in rb]
    out = {"a": a, "b": b, "cases": len(common), "agree": 0, "both_right": 0, "only_a": 0, "only_b": 0,
           "both_wrong": 0, "disagreements": []}
    for c in common:
        xa, xb = ra[c], rb[c]
        ma, mb = int(xa["match"]), int(xb["match"])
        out["both_right"] += ma and mb
        out["only_a"] += ma and not mb
        out["only_b"] += mb and not ma
        out["both_wrong"] += (not ma) and (not mb)
        if xa["answer"] == xb["answer"]:
            out["agree"] += 1
            continue
        label = xa.get("label", "")
        right = "a" if xa["answer"] == label else "b" if xb["answer"] == label else "neither"
        out["disagreements"].append({"case_id": c, "split": xa.get("split", ""), "label": label,
                                     "a_answer": xa["answer"], "b_answer": xb["answer"], "right": right})
    out["agreement"] = out["agree"] / len(common) if common else 0.0
    return out


def reply_reason(text):
    """The "reason" field of a JSON reply, or an empty string."""
    if not text or "{" not in text:
        return ""
    dec = json.JSONDecoder()
    found = ""
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("reason"), str):
            found = obj["reason"]
    return found


def split_access(access):
    """(callable model ids, {model id: reason}) from runner.check_access output."""
    ok = [m for m, v in access.items() if v == "ok"]
    return ok, {m: v for m, v in access.items() if v != "ok"}


class LiveFeed:
    """Running totals for the per case progress feed during a run."""

    def __init__(self, total, started=None):
        self.total = total
        self.started = time.time() if started is None else started
        self.done = self.right = self.wrong = 0
        self.cost_usd = 0.0
        self.skipped = []
        self.rows = []
        self.by_model = defaultdict(lambda: [0, 0])

    def add(self, model_id, row, step=1):
        self.done += step
        if row is None:
            self.skipped.append(model_id)
            return
        ok = bool(int(row.get("match") or 0))
        if ok:
            self.right += 1
        else:
            self.wrong += 1
        self.by_model[model_id][0 if ok else 1] += 1
        self.cost_usd += _f(row.get("true_cost_usd"), 0.0) or 0.0
        self.rows.append({"#": self.done, "Model": R.display_name(model_id), "Case": row.get("case_id", ""),
                          "Answer": row.get("answer", ""), "Label": row.get("label", ""),
                          "Result": "Right" if ok else "Wrong", "ms": _f(row.get("latency_ms"))})

    def elapsed_s(self, now=None):
        return (time.time() if now is None else now) - self.started

    def recent(self, n=12):
        return list(reversed(self.rows[-n:]))

    def summary(self, now=None):
        return {"done": self.done, "total": self.total, "right": self.right, "wrong": self.wrong,
                "cost_usd": round(self.cost_usd, 6), "elapsed_s": round(self.elapsed_s(now), 1),
                "skipped": list(self.skipped)}


def checker_comparison(r):
    """One row per model for the model alone vs with checker table. Empty for a normal run."""
    if not (r.run or {}).get("with_checker"):
        return []
    keys = ("alone_accuracy", "agrees_rules_first", "accuracy", "unsafe_errors", "extra_human_reviews", "automation_rate",
            "checker_retries", "cost_increase_pct", "latency_increase_pct", "meets_accuracy_floor")
    return [dict({"model_id": s["model_id"], "name": R.display_name(s["model_id"])},
                 **{k: s.get(k) for k in keys}) for s in r.summary]
