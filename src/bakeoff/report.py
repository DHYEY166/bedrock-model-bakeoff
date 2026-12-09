"""Write results to CSV, JSON and Markdown."""
import csv
import json
import os

from bakeoff.mock import MOCK_BANNER
from bakeoff.scoring import confusions, verdict

SUMMARY_COLS = [
    ("model_id", "model"), ("accuracy", "exact match"), ("judge_avg_0_10", "judge 0-10"),
    ("json_valid_first_rate", "JSON valid first try"), ("repair_retries", "retries"),
    ("true_cost_usd", "true cost USD"), ("cost_per_1k_cases_usd", "USD per 1k cases"),
    ("latency_p50_ms", "p50 ms"), ("latency_p95_ms", "p95 ms"), ("composite", "composite"),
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


def _fmt(key, v):
    if key == "accuracy" and v not in ("", None):
        return f"{float(v) * 100:.1f}%"
    if key == "json_valid_first_rate" and v not in ("", None):
        return f"{float(v) * 100:.0f}%"
    return "" if v is None else str(v)


def summary_markdown(summary, notes, weights, rows, mock=False, skipped=None, judge_cost=None,
                     task_name="", region=""):
    lines = []
    if mock:
        lines += [f"> {MOCK_BANNER}", ""]
    lines.append("## Bake-off results" + (f": {task_name}" if task_name else ""))
    lines.append("")
    if summary:
        lines.append(f"Region: {region or 'n/a'}. Cases per model: {summary[0]['cases']}.")
        lines.append("")
    lines.append("| " + " | ".join(h for _, h in SUMMARY_COLS) + " |")
    lines.append("|" + "---|" * len(SUMMARY_COLS))
    for s in summary:
        lines.append("| " + " | ".join(_fmt(k, s.get(k, "")) for k, _ in SUMMARY_COLS) + " |")
    lines.append("")
    w = ", ".join(f"{v:.2f} {k}" for k, v in weights.items() if v)
    lines.append(f"Composite weights used: {w or 'none'}. Correctness source: "
                 f"{summary[0]['correctness_source'] if summary else 'n/a'}.")
    lines.append("")
    lines.append(f"**{verdict(summary, mock)}**")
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
              skipped=None, mock=False, meta=None):
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "rows.csv"), rows)
    write_csv(os.path.join(out_dir, "summary.csv"), summary)
    if judge_rows:
        write_csv(os.path.join(out_dir, "judge.csv"), judge_rows)
    if answers is not None:
        with open(os.path.join(out_dir, "answers.json"), "w", encoding="utf-8") as f:
            json.dump([{"model_id": m, "case_id": c, "answer": t} for (m, c), t in answers.items()], f, indent=1)
    meta = dict(meta or {})
    meta.update({"mock": mock, "skipped": skipped or {}, "judge_cost_usd": judge_cost})
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    md = summary_markdown(summary, notes, weights, rows, mock, skipped, judge_cost,
                          meta.get("task", ""), meta.get("region", ""))
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md
