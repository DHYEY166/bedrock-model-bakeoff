"""Write results to CSV, JSON and Markdown."""
import csv
import json
import os

from bakeoff.mock import MOCK_BANNER
from bakeoff.scoring import (DEFAULT_MIN_ACCURACY, below_floor, confusions, floor_of, floor_percent, splits_in,
                             summarize_by_split, verdict)

SUMMARY_COLS = [
    ("model_id", "model"), ("accuracy", "exact match"), ("judge_avg_0_10", "judge 0-10"),
    ("json_valid_first_rate", "JSON valid first try"), ("repair_retries", "retries"),
    ("true_cost_usd", "true cost USD"), ("cost_per_1k_cases_usd", "USD per 1k cases"),
    ("latency_p50_ms", "p50 ms"), ("latency_p95_ms", "p95 ms"), ("composite", "composite"),
    ("meets_accuracy_floor", "accuracy floor"),
]


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _fmt(key, v, floor=DEFAULT_MIN_ACCURACY, reason=None):
    if key == "meets_accuracy_floor" and reason is not None:
        return reason
    if key == "meets_accuracy_floor":
        if floor <= 0:
            return "no floor"
        return f"below {floor_percent(floor)} floor" if below_floor({"meets_accuracy_floor": v}) else "ok"
    if key == "accuracy" and v not in ("", None):
        return f"{float(v) * 100:.1f}%"
    if key == "json_valid_first_rate" and v not in ("", None):
        return f"{float(v) * 100:.0f}%"
    return "" if v is None else str(v)


def split_markdown(summary, rows, checker=False):
    """A table of accuracy per split, or an empty list when the run has no splits."""
    names = splits_in(rows)
    if not names:
        return []
    head = ["model"] + [f"{n} ({next((s.get('cases_' + n) for s in summary if s.get('cases_' + n)), 0)} cases)"
                        for n in names]
    if len(names) == 2:
        head.append("change")
    floor = floor_of(summary)
    if floor > 0:
        head.append("accuracy floor")
    lines = ["", "### Results by split", "", "Exact match accuracy on each split. The holdout cases were not used "
             "to write the policy, so a big drop there means the model leans on the original cases.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for s in summary:
        accs = [s.get(f"accuracy_{n}", "") for n in names]
        cells = [s["model_id"]] + [f"{float(a) * 100:.1f}%" if a not in ("", None) else "n/a" for a in accs]
        if len(names) == 2:
            both = all(a not in ("", None) for a in accs)
            cells.append(f"{(float(accs[1]) - float(accs[0])) * 100:+.1f} pts" if both else "n/a")
        if floor > 0:
            cells.append(_fmt("meets_accuracy_floor", s.get("meets_accuracy_floor"), floor,
                              scoring_reason(s) if checker else None))
        lines.append("| " + " | ".join(cells) + " |")
    if checker and floor > 0:
        head[head.index("accuracy floor")] = "pick rule"
        for k, line in enumerate(lines):
            if line.startswith("| model |") and line.endswith("| accuracy floor |"):
                lines[k] = line[: -len("accuracy floor |")] + "pick rule |"
    if checker:
        lines[lines.index("### Results by split") + 2] = lines[lines.index("### Results by split") + 2] + \
            " The last column shows whether the model passes the checker pick rule, and why not."
    return lines


def scoring_reason(s):
    from bakeoff.scoring import checker_fail_reason
    return s.get("floor_reason") or checker_fail_reason(s)


def summary_markdown(summary, notes, weights, rows, mock=False, skipped=None, judge_cost=None,
                     task_name="", region="", checker=False):
    lines = []
    if mock:
        lines += [f"> {MOCK_BANNER}", ""]
    lines.append("## Bake-off results" + (f": {task_name}" if task_name else ""))
    lines.append("")
    if summary:
        lines.append(f"Region: {region or 'n/a'}. Cases per model: {summary[0]['cases']}.")
        lines.append("")
    floor = floor_of(summary)
    cols = [c for c in SUMMARY_COLS if c[0] != "meets_accuracy_floor" or floor > 0]
    heads = [h for _, h in cols]
    if checker and heads and heads[-1] == "accuracy floor":
        heads[-1] = "pick rule"
    lines.append("| " + " | ".join(heads) + " |")
    lines.append("|" + "---|" * len(cols))
    for s in summary:
        lines.append("| " + " | ".join(_fmt(k, s.get(k, ""), floor, scoring_reason(s) if checker else None)
                                       for k, _ in cols) + " |")
    lines.append("")
    if checker and summary:
        cap = summary[0].get("max_unsafe_used") or 0.01
        lines.append(f"Pick rule column: a model can be picked only with an unsafe error rate of at most "
                     f"{floor_percent(float(cap))} and at least {floor_percent(floor)} of the cases a person does not "
                     "need decided automatically and right. The verdict is at the end, under Model alone vs with "
                     "checker.")
        lines.append("")
    elif floor > 0 and summary:
        lines.append(f"Accuracy floor: {floor_percent(floor)}. A model below the floor is listed after the models "
                     "that pass it and cannot be picked to ship. The floor uses exact match accuracy.")
        lines.append("")
    w = ", ".join(f"{v:.2f} {k}" for k, v in weights.items() if v)
    lines.append(f"Composite weights used: {w or 'none'}. Correctness source: "
                 f"{summary[0]['correctness_source'] if summary else 'n/a'}.")
    lines.append("")
    if not checker:
        lines.append(f"**{verdict(summary, mock)}**")
    lines += split_markdown(summary, rows, checker)
    for n in notes:
        lines += ["", f"Note: {n}"]
    if judge_cost is not None:
        lines += ["", "Blind judge cost (not part of any model's cost): $" f"{judge_cost}"]
    conf = confusions(rows)
    if conf:
        lines += ["", "Most common mistakes (label -> answer, all models):", ""]
        lines += [f"- {lab} -> {ans}: {n}" for (lab, ans), n in conf]
    if skipped:
        lines += ["", "Skipped models (not scored):", ""]
        lines += [f"- {m}: {why}" for m, why in skipped.items()]
    return "\n".join(lines) + "\n"


def write_all(out_dir, rows, answers, summary, notes, weights, judge_rows=None, judge_cost=None,
              skipped=None, mock=False, meta=None, prices=None):
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "rows.csv"), rows)
    write_csv(os.path.join(out_dir, "summary.csv"), summary)
    by_split = summarize_by_split(rows, prices)
    if by_split:
        write_csv(os.path.join(out_dir, "by_split.csv"), by_split)
    if judge_rows:
        write_csv(os.path.join(out_dir, "judge.csv"), judge_rows)
    if answers is not None:
        with open(os.path.join(out_dir, "answers.json"), "w", encoding="utf-8") as f:
            json.dump([{"model_id": m, "case_id": c, "answer": t} for (m, c), t in answers.items()], f, indent=1)
    meta = dict(meta or {})
    meta.update({"mock": mock, "skipped": skipped or {}, "judge_cost_usd": judge_cost})
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    checked = bool(meta.get("with_checker"))
    md = summary_markdown(summary, notes, weights, rows, mock, skipped, judge_cost,
                          meta.get("task", ""), meta.get("region", ""), checker=checked)
    if checked:
        md = md + "\n" + checker_markdown(summary, mock, meta.get("retry_mode") or "answer")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md


def _p(v):
    return "" if v in ("", None) else f"{float(v) * 100:.1f}%"


def _inc(v):
    return "" if v in ("", None) else f"{float(v):+.1f}%"


def retry_mode_lines(retry_mode):
    mode = retry_mode or "answer"
    if mode == "facts":
        return ["Retry mode: facts. The retry message showed the model its own decision, the judgment facts with "
                "quotes and the structured facts. The model was not told the answer: the rules' decision and the "
                "deciding rule were left out.", ""]
    return ["Retry mode: answer. The retry message told the model the rules' decision and the deciding rule.", ""]


def checker_markdown(summary, mock=False, retry_mode="answer"):
    """The model alone vs with checker section of summary.md for a --with-checker run."""
    from bakeoff import scoring
    lines = ["## Model alone vs with checker", ""] + retry_mode_lines(retry_mode) + [
             "",
             "Agrees with rules first try is the share of cases where the model's first decision already matched "
             "the rules applied to its own extracted facts. A low value with many retries means the checker did "
             "most of the work." + (" The retry message tells the model the rules' decision and the deciding rule, "
                                    "so a model can pass the retry by copying that decision."
                                    if (retry_mode or "answer") == "answer" else
                                    " The retry did not include the answer."),
             "Model alone is the decision the model gave in its first reply. With checker is the final decision "
             "after the policy rules and at most one retry. An unsafe error is a wrong final decision that is not "
             "human_review. An extra human review is a case sent to a person when the label is not human_review.", "",
             "| model | alone accuracy | with checker accuracy | Unsafe errors | extra human reviews | automation | "
             "checker retries | agrees with rules first try | cost increase | p50 latency increase | passes |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['model_id']} | {_p(s.get('alone_accuracy'))} | {_p(s.get('accuracy'))} | "
                     f"{s.get('unsafe_errors', '')} | {s.get('extra_human_reviews', '')} | "
                     f"{_p(s.get('automation_rate'))} | {s.get('checker_retries', '')} | "
                     f"{_p(s.get('agrees_rules_first'))} | "
                     f"{_inc(s.get('cost_increase_pct'))} | {_inc(s.get('latency_increase_pct'))} | "
                     f"{'yes' if s.get('meets_accuracy_floor') else 'no'} |")
    if summary:
        lines += ["", f"Pick rule: unsafe error rate at most {scoring.floor_percent(summary[0].get('max_unsafe_used', 0.01))}"
                  f" and at least {scoring.floor_percent(summary[0].get('min_accuracy_used', 0.9))} of the cases a "
                  "person does not need (label not human_review) decided automatically and right. "
                  "Cost increase compares with the decision call alone in this run, which already includes the "
                  "facts in its reply.", ""]
    lines += ["**" + scoring.verdict_checked(summary, mock) + "**", ""]
    return "\n".join(lines)
