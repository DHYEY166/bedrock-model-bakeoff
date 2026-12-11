"""Read the files a bake-off run writes and shape them for a person to look at.

Nothing here needs Streamlit. The UI and the tests both use these functions.
Files read: rows.csv (required), summary.csv, judge.csv, answers.json, run.json, summary.md.
"""
import csv
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from bakeoff import report, scoring
from bakeoff.paths import FULL_TASK
from bakeoff.pricing import NO_PRICE, cost_usd, load_prices
from bakeoff.task import load_task

NUMERIC = ("accuracy", "judge_avg_0_10", "json_valid_first_rate", "true_cost_usd", "cost_per_1k_cases_usd",
           "latency_p50_ms", "latency_p95_ms", "composite", "alone_accuracy", "unsafe_error_rate",
           "automation_rate", "automation_coverage", "alone_cost_usd", "cost_increase_pct", "alone_latency_p50_ms",
           "latency_increase_pct", "max_unsafe_used", "agrees_rules_first", "min_accuracy_used")
INTEGER = ("cases", "labeled_cases", "repair_retries", "invalid_answers", "failed_calls", "input_tokens",
           "output_tokens", "unsafe_errors", "extra_human_reviews", "checker_retries")


class ResultsNotFound(Exception):
    """The folder has no rows.csv."""


@dataclass
class ResultDir:
    label: str
    path: str
    mtime: float = 0.0


@dataclass
class Results:
    source: str
    path: str | None
    summary: list
    rows: list
    judge_rows: list
    run: dict
    answers: dict
    notes: list
    skipped: dict
    mock: bool
    splits: list
    case_count: int
    files: dict = field(default_factory=dict)
    min_accuracy: float = scoring.DEFAULT_MIN_ACCURACY


# ---------------------------------------------------------------- loading
def _num(v):
    if v in ("", None) or v == NO_PRICE:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _normalize(summary):
    out = []
    for s in summary:
        s = dict(s)
        for k in list(s):
            if k in NUMERIC or k.startswith("accuracy_"):
                s[k] = _num(s[k])
            elif k in INTEGER or k.startswith("cases_"):
                s[k] = int(float(s[k])) if _num(s[k]) is not None else 0
        out.append(s)
    return out


def _notes_from_markdown(path):
    if not path.exists():
        return []
    return [line[len("Note: "):] for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("Note: ")]


def load_results(path, source=None):
    p = Path(path)
    if not (p / "rows.csv").exists():
        raise ResultsNotFound(f"no rows.csv in {p}")
    rows = report.read_csv(p / "rows.csv")
    judge_rows = report.read_csv(p / "judge.csv") if (p / "judge.csv").exists() else []
    run = json.loads((p / "run.json").read_text(encoding="utf-8")) if (p / "run.json").exists() else {}
    answers = {}
    if (p / "answers.json").exists():
        for a in json.loads((p / "answers.json").read_text(encoding="utf-8")):
            answers[(a["model_id"], a["case_id"])] = a.get("answer", "")
    notes = _notes_from_markdown(p / "summary.md")
    if (p / "summary.csv").exists():
        summary = _normalize(report.read_csv(p / "summary.csv"))
    else:
        weights = run.get("weights_requested") or scoring.DEFAULT_WEIGHTS
        summary, notes, _ = scoring.summarize(rows, judge_rows, load_prices()["models"],
                                              run.get("correctness", "accuracy"), weights)
        summary = _normalize(summary)
    mock = bool(run.get("mock")) or any(str(r.get("mock")) == "1" for r in rows)
    # The floor comes from run.json. An older run has none, so the default floor is used.
    # The saved summary may predate the floor, so it is marked and ordered again here.
    try:
        min_accuracy = float(run.get("min_accuracy", scoring.DEFAULT_MIN_ACCURACY))
    except (TypeError, ValueError):
        min_accuracy = scoring.DEFAULT_MIN_ACCURACY
    if run.get("with_checker"):
        # The pick rule of a checker run (unsafe errors and automation) is saved in summary.csv.
        for s in summary:
            s["meets_accuracy_floor"] = not scoring.below_floor(s)
        scoring.add_checker_reasons(summary)
        summary.sort(key=lambda s: (not s["meets_accuracy_floor"], s.get("composite") is None,
                                    -(s.get("composite") or 0), s["model_id"]))
    else:
        scoring.apply_accuracy_floor(summary, min_accuracy)
    return Results(
        source=source or p.name, path=str(p), summary=summary, rows=rows, judge_rows=judge_rows, run=run,
        answers=answers, notes=notes, skipped=dict(run.get("skipped") or {}), mock=mock,
        splits=scoring.splits_in(rows), case_count=len({r["case_id"] for r in rows}),
        files={n: str(p / n) for n in ("summary.md", "summary.csv", "rows.csv", "by_split.csv", "judge.csv")
               if (p / n).exists()},
        min_accuracy=min_accuracy)


def find_result_dirs(root="."):
    """Result folders under root/results, newest first. The folder root/results itself counts too."""
    base = Path(root) / "results"
    found = []
    if not base.is_dir():
        return found
    if (base / "rows.csv").exists():
        found.append(ResultDir("results", str(base), (base / "rows.csv").stat().st_mtime))
    for child in sorted(base.iterdir()):
        if child.is_dir() and (child / "rows.csv").exists():
            found.append(ResultDir(child.name, str(child), (child / "rows.csv").stat().st_mtime))
    return sorted(found, key=lambda d: -d.mtime)


# ---------------------------------------------------------------- names
@lru_cache(maxsize=1)
def _price_models():
    return load_prices()["models"]


def display_name(model_id):
    return _price_models().get(model_id, {}).get("name") or model_id


def provider_of(model_id):
    known = _price_models().get(model_id, {}).get("provider")
    if known:
        return known
    parts = model_id.split(".")
    if parts[0] in ("us", "eu", "apac", "global", "jp", "au") and len(parts) > 1:
        parts = parts[1:]
    return parts[0].capitalize() if parts and parts[0] else ""


# ---------------------------------------------------------------- views
def leaderboard(r):
    """Ranked rows for the leaderboard table."""
    out = []
    rank = 0
    floor = r.min_accuracy
    for s in r.summary:
        scored = s.get("composite") is not None
        under = (not s.get("meets_accuracy_floor", True)) if r.run.get("with_checker")             else not scoring.meets_floor(s.get("accuracy"), floor)
        if scored:
            rank += 1
        row = {
            "rank": rank if scored else None,
            "is_winner": scored and not under and rank == 1, "model_id": s["model_id"],
            "below_floor": under,
            "floor_note": (s.get("floor_reason") or scoring.checker_fail_reason(s, floor)
                           if r.run.get("with_checker") else f"below {scoring.floor_percent(floor)} floor")
            if under else "",
            "name": display_name(s["model_id"]), "provider": provider_of(s["model_id"]),
            "composite": s.get("composite"), "accuracy": s.get("accuracy"), "judge": s.get("judge_avg_0_10"),
            "json_valid": s.get("json_valid_first_rate"), "cost_total": s.get("true_cost_usd"),
            "cost_per_1k": _num(s.get("cost_per_1k_cases_usd")), "p50": s.get("latency_p50_ms"),
            "p95": s.get("latency_p95_ms"), "retries": s.get("repair_retries", 0),
            "invalid": s.get("invalid_answers", 0), "cases": s.get("cases", 0),
        }
        for name in r.splits:
            row[f"accuracy_{name}"] = s.get(f"accuracy_{name}")
        if len(r.splits) == 2:
            a, b = row[f"accuracy_{r.splits[0]}"], row[f"accuracy_{r.splits[1]}"]
            row["split_change"] = (b - a) if a is not None and b is not None else None
        out.append(row)
    return out


def kpis(r):
    """The numbers for the top cards, or None when no model has a score."""
    board = [b for b in leaderboard(r) if b["rank"]]
    passing = [b for b in board if not b["below_floor"]]
    if not passing:
        return None
    win = passing[0]
    with_cost = [b for b in board if b["cost_total"] is not None]
    with_acc = [b for b in board if b["accuracy"] is not None]
    with_lat = [b for b in board if b["p50"] is not None]

    def pick(b):
        return {"model_id": b["model_id"], "name": b["name"], "accuracy": b["accuracy"],
                "cost_total": b["cost_total"], "cost_per_1k": b["cost_per_1k"], "p50": b["p50"]}

    return {
        "winner": {"model_id": win["model_id"], "name": win["name"], "provider": win["provider"],
                   "composite": win["composite"]},
        "accuracy": win["accuracy"], "judge": win["judge"], "cost_total": win["cost_total"],
        "cost_per_1k": win["cost_per_1k"], "latency_p50_ms": win["p50"], "latency_p95_ms": win["p95"],
        "cases": r.case_count, "models": len(board),
        "cheapest": pick(min(with_cost, key=lambda b: b["cost_total"])) if with_cost else None,
        "best_accuracy": pick(max(with_acc, key=lambda b: b["accuracy"])) if with_acc else None,
        "fastest": pick(min(with_lat, key=lambda b: b["p50"])) if with_lat else None,
        "winner_splits": {n: win.get(f"accuracy_{n}") for n in r.splits},
        "min_accuracy": r.min_accuracy,
    }


def verdict_text(r):
    """The one sentence recommendation from scoring.verdict, using the loaded numbers."""
    rows = []
    for s in r.summary:
        s = dict(s)
        for k in NUMERIC:
            if s.get(k) is None:
                s[k] = NO_PRICE if k in ("true_cost_usd", "cost_per_1k_cases_usd") else ""
        rows.append(s)
    if r.run.get("with_checker"):
        return scoring.verdict_checked(rows, r.mock)
    scoring.apply_accuracy_floor(rows, r.min_accuracy)
    return scoring.verdict(rows, r.mock, r.min_accuracy)


def per_split(r):
    """One row per model and split, for the split chart and table."""
    out = []
    for s in scoring.summarize_by_split(r.rows, _price_models()):
        s = dict(s)
        s["name"] = display_name(s["model_id"])
        s["accuracy"] = _num(s["accuracy"])
        s["true_cost_usd"] = _num(s["true_cost_usd"])
        s["latency_p50_ms"] = _num(s["latency_p50_ms"])
        out.append(s)
    return out


def _by_case(rows):
    cases = {}
    for row in rows:
        cases.setdefault(row["case_id"], []).append(row)
    return cases


def case_matrix(r, split=None, only_misses=False, query="", label=None, disagree=False, case_ids=None):
    """One row per case with each model's answer. Filter by split, label, misses (any model wrong),
    disagreement between models, a list of case IDs and a text in the case ID."""
    out = []
    wanted = set(case_ids) if case_ids is not None else None
    for cid, rows in _by_case(r.rows).items():
        first = rows[0]
        if split and split != "all" and first.get("split", "") != split:
            continue
        if label and label != "all" and first.get("label", "") != label:
            continue
        if wanted is not None and cid not in wanted:
            continue
        if query and query.lower() not in cid.lower():
            continue
        misses = sum(1 for x in rows if not int(x["match"]))
        if only_misses and misses == 0:
            continue
        if disagree and len({x["answer"] for x in rows}) < 2:
            continue
        out.append({"case_id": cid, "split": first.get("split", ""), "label": first.get("label", ""),
                    "misses": misses,
                    "answers": {x["model_id"]: {"answer": x["answer"], "match": bool(int(x["match"]))}
                                for x in rows}})
    return out


def case_detail(r, case_id):
    """What every model answered for one case, with the expected label."""
    prices = _price_models()
    judge = {j["model_id"]: _num(j.get("judge_score")) for j in r.judge_rows if j["case_id"] == case_id}
    out = []
    for x in _by_case(r.rows).get(case_id, []):
        cost = cost_usd(prices, x["model_id"], int(x["input_tokens"]), int(x["output_tokens"]))
        out.append({
            "model_id": x["model_id"], "name": display_name(x["model_id"]), "answer": x["answer"],
            "label": x.get("label", ""), "match": bool(int(x["match"])), "error": x.get("error", ""),
            "input_tokens": int(x["input_tokens"]), "output_tokens": int(x["output_tokens"]),
            "latency_ms": _num(x.get("latency_ms")), "cost_usd": cost, "judge_score": judge.get(x["model_id"]),
            "retry": bool(int(x.get("repair_retry") or 0)), "raw": r.answers.get((x["model_id"], case_id), ""),
        })
    return out


# ---------------------------------------------------------------- bundled case text
@lru_cache(maxsize=1)
def _bundled_cases():
    task = load_task(config=FULL_TASK)
    return task, {task.case_id(c): c for c in task.cases}


def case_input(case_id):
    """What the models were shown for a bundled dispute case. None for any other case ID."""
    task, cases = _bundled_cases()
    c = cases.get(case_id)
    return task.model_input(c) if c else None


def case_rationale(case_id):
    """The hand written reason behind a holdout label. It is for people and is never sent to a model."""
    _, cases = _bundled_cases()
    return (cases.get(case_id) or {}).get("label_rationale", "") or ""


def results_base_dir():
    """Where the app saves live runs (BAKEOFF_RESULTS_DIR, default ./results)."""
    return os.environ.get("BAKEOFF_RESULTS_DIR", "results")
