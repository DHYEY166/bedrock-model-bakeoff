"""Command line for the Bedrock model bake-off.

Examples:
  bakeoff --estimate --judge
  bakeoff --mock --list-models
  bakeoff --mock --models us.amazon.ergo-1.0,openai.gpt-oss-120b-1:0 --judge
  bakeoff --list-models
  bakeoff --pick --check-access --limit 5
  bakeoff --models us.amazon.ergo-1.0,us.amazon.nova-2-lite-v1:0 --judge
  bakeoff --data my_cases.csv --policy my_policy.md --label-column expected --models ...
  bakeoff --score-only --out-dir results
  bakeoff --rescore results/full-run
  bakeoff --rescore results/full-run --min-accuracy 0.95
"""
import argparse
import json
import shutil
import os
import sys
import time

from bakeoff import catalog, clients, estimate, judge, report, runner, scoring
from bakeoff.mock import MOCK_BANNER
from bakeoff.paths import FULL_TASK
from bakeoff.pricing import load_prices
from bakeoff.task import build_prompt, load_task, select_cases


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="bakeoff", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("task (default: the bundled card dispute example)")
    g.add_argument("--task", help="task.json with data, policy, labels and prompt settings")
    g.add_argument("--data", help="CSV with one case per row")
    g.add_argument("--policy", help="policy or instructions file sent with every case")
    g.add_argument("--id-column", help="column with a unique case ID (default: id, or row number)")
    g.add_argument("--label-column", help="column with the expected answer (default: label)")
    g.add_argument("--labels", help="allowed answers, comma separated (default: values in the label column)")
    g.add_argument("--answer-field", help="JSON key the model must fill (default: decision)")
    g.add_argument("--hidden-columns", help="columns that are never sent to a model, comma separated")
    g.add_argument("--split-column", help="column that names the split of each case (for results by split)")
    g.add_argument("--dataset", choices=["all", "original", "holdout"], default="all",
                   help="bundled dispute cases to run: all 74, the original 40, or the 34 holdout cases (default all)")

    m = ap.add_argument_group("models")
    m.add_argument("--region", default="us-east-1", help="Bedrock Region to list and call models in")
    m.add_argument("--list-models", action="store_true", help="print text models grouped by company and exit")
    m.add_argument("--pick", action="store_true", help="choose models from the company list interactively")
    m.add_argument("--models", help="comma separated model or inference profile IDs")
    m.add_argument("--no-global", action="store_true", help="hide global.* inference profiles in the list")
    m.add_argument("--check-access", action="store_true",
                   help="one tiny call per model first, then skip models you cannot call")
    m.add_argument("--yes", action="store_true", help=f"run more than {catalog.SOFT_MODEL_CAP} models without asking")

    r = ap.add_argument_group("run")
    r.add_argument("--mock", action="store_true", help="no AWS calls, fake models and answers (testing only)")
    r.add_argument("--limit", type=int, help="only the first N cases (cheap smoke test)")
    r.add_argument("--per-split", type=int, help="only the first N cases of every split (smoke test on both splits)")
    r.add_argument("--estimate", action="store_true",
                   help="print a cost estimate from prices.json and exit. No AWS credentials needed")
    r.add_argument("--max-cost", type=float, metavar="USD",
                   help="stop before any call when the HIGH cost estimate is above this many USD")
    r.add_argument("--workers", type=int, default=4, help="parallel cases per model (default 4)")
    r.add_argument("--max-tokens", type=int, default=8192,
                   help="maxTokens for every model (default 8192, the Amazon Ergo model card recommends 8192+)")
    r.add_argument("--prices", help="price file (default: the bundled prices.json)")
    r.add_argument("--out-dir", default="results", help="where results are written (default results/)")
    r.add_argument("--seed", type=int, default=7)

    s = ap.add_argument_group("scoring")
    s.add_argument("--judge", action="store_true", help="add the blind judge (one extra call per case)")
    s.add_argument("--with-checker", action="store_true",
                   help="run the triage policy checker on every answer: the model also returns the judgment facts "
                        "with quotes, the rules decide, one retry on a disagreement, then human_review")
    s.add_argument("--retry-mode", choices=["answer", "facts"], default="facts",
                   help="with --with-checker: the checker retry message. facts (default) leaves both out, so the model is not told the answer. answer tells the model the rules' "
                        "decision and rule id, for comparison")
    s.add_argument("--max-unsafe", type=float, default=scoring.DEFAULT_MAX_UNSAFE, metavar="X",
                   help="with --with-checker: highest unsafe error rate a model may have to be picked (default 0.01)")
    s.add_argument("--judge-model", default=judge.DEFAULT_JUDGE)
    s.add_argument("--correctness", choices=["accuracy", "judge"], default="accuracy",
                   help="correctness term in the composite score")
    s.add_argument("--weights", default="0.6,0.2,0.2", help="correctness,cost,latency (default 0.6,0.2,0.2)")
    s.add_argument("--score-only", action="store_true", help="rebuild the summary from saved results")
    s.add_argument("--min-accuracy", type=float, default=None, metavar="X",
                   help="accuracy floor for the ship pick, 0 to 1 (default 0.90). A model below it is listed "
                        "but never picked. Use 0 to turn the floor off")
    s.add_argument("--rescore", metavar="RESULTS_DIR",
                   help="rebuild summary.md, summary.csv and by_split.csv from a saved run, with no model calls. "
                        "Writes in place, or to --out-dir when it is given")
    ap.set_defaults(out_dir=None)
    args = ap.parse_args(argv)
    import sys
    given = sys.argv[1:] if argv is None else list(argv)
    args.retry_mode_given = any(a == "--retry-mode" or a.startswith("--retry-mode=") for a in given)
    if args.min_accuracy is not None and not 0 <= args.min_accuracy <= 1:
        ap.error("--min-accuracy must be between 0 and 1, for example 0.90")
    return args


def floor_for(args, run):
    """--min-accuracy, else the floor saved in run.json, else the default 0.90."""
    if args.min_accuracy is not None:
        return args.min_accuracy
    saved = (run or {}).get("min_accuracy")
    try:
        return float(saved) if saved is not None else scoring.DEFAULT_MIN_ACCURACY
    except (TypeError, ValueError):
        return scoring.DEFAULT_MIN_ACCURACY


def read_run(folder):
    path = os.path.join(folder, "run.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rescore(args, prices):
    """Rebuild the summary of a saved run from rows.csv, judge.csv and run.json. No model calls."""
    src = args.rescore
    if not os.path.exists(os.path.join(src, "rows.csv")):
        raise SystemExit(f"Cannot rescore {src}: no rows.csv there. Point --rescore at a results folder.")
    dst = args.out_dir or src
    if os.path.abspath(dst) != os.path.abspath(src):
        os.makedirs(dst, exist_ok=True)
        for name in ("rows.csv", "judge.csv", "run.json", "answers.json"):
            if os.path.exists(os.path.join(src, name)):
                shutil.copy2(os.path.join(src, name), os.path.join(dst, name))
    rows = report.read_csv(os.path.join(src, "rows.csv"))
    jpath = os.path.join(src, "judge.csv")
    judge_rows = report.read_csv(jpath) if os.path.exists(jpath) else []
    run = read_run(src)
    floor = floor_for(args, run)
    weights = run.get("weights_requested") or scoring.DEFAULT_WEIGHTS
    if args.weights != "0.6,0.2,0.2":
        weights = parse_weights(args.weights)
    checked = bool(run.get("with_checker"))
    if checked:
        max_unsafe = float(run.get("max_unsafe") or scoring.DEFAULT_MAX_UNSAFE)
        if args.max_unsafe != scoring.DEFAULT_MAX_UNSAFE:
            max_unsafe = args.max_unsafe
        summary, notes, used = scoring.summarize_checked(rows, prices, weights, floor, max_unsafe)
    else:
        summary, notes, used = scoring.summarize(rows, judge_rows, prices, run.get("correctness", "accuracy"),
                                                 weights, floor)
    mock = bool(run.get("mock")) or any(str(r.get("mock")) == "1" for r in rows)
    md = report.summary_markdown(summary, notes, used, rows, mock, run.get("skipped") or {},
                                 run.get("judge_cost_usd"), run.get("task", ""), run.get("region", ""),
                                 checker=checked)
    if checked:
        md = md + "\n" + report.checker_markdown(summary, mock, run.get("retry_mode") or "answer")
    report.write_csv(os.path.join(dst, "summary.csv"), summary)
    by_split = scoring.summarize_by_split(rows, prices)
    if by_split:
        report.write_csv(os.path.join(dst, "by_split.csv"), by_split)
    with open(os.path.join(dst, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    if run or os.path.exists(os.path.join(dst, "run.json")):
        run["min_accuracy"] = floor
        run["weights_used"] = used
        with open(os.path.join(dst, "run.json"), "w", encoding="utf-8") as fh:
            json.dump(run, fh, indent=2)
    print(md)
    how = "with the checker pick rule" if checked else f"with an accuracy floor of {scoring.floor_percent(floor)}"
    print(f"Rescored {src} {how}. Written to {dst}/. No model was called.")
    return 0


def parse_weights(text):
    parts = [float(x) for x in text.split(",")]
    if len(parts) != 3 or any(p < 0 for p in parts) or sum(parts) <= 0:
        raise SystemExit("--weights needs three non negative numbers, for example 0.6,0.2,0.2")
    return dict(zip(["correctness", "cost", "latency"], parts))


def get_catalog(args, prices):
    control = clients.control_client(args.region, args.mock)
    try:
        entries, warning = catalog.discover(control, args.region, prices, include_global=not args.no_global)
    except catalog.DiscoveryError as e:
        raise SystemExit(f"Could not list models: {e}\nCheck that your IAM identity allows "
                         "bedrock:ListFoundationModels and bedrock:ListInferenceProfiles.")
    if args.mock:
        print("MOCK model list. A fixed sample for testing, not your live Bedrock list.\n")
    if warning:
        print("warning: " + warning)
    return entries


def pick_interactively(entries, input_fn=input):
    print(catalog.format_catalog(entries))
    while True:
        try:
            text = input_fn("\nPick models by number, range, company or ID (example: 1,3-5,Meta). "
                            "'all' for everything: ")
        except EOFError:
            return []
        chosen, problems = catalog.parse_selection(text, entries)
        for p in problems:
            print("  " + p)
        if chosen and not problems:
            return chosen
        if not chosen:
            print("  nothing selected, try again")


def confirm_many(n, args, input_fn=input):
    if n <= catalog.SOFT_MODEL_CAP:
        return True
    print(f"warning: {n} models selected. Every model runs every case, so cost and time grow with each "
          f"model. {catalog.SOFT_MODEL_CAP} or fewer is a good size. Use --limit for a smoke test first.")
    if args.mock or args.yes:
        return True
    if not sys.stdin.isatty():
        print("Add --yes to run this many models.")
        return False
    return input_fn("Continue? [y/N] ").strip().lower() in ("y", "yes")


def _main(argv=None):
    args = parse_args(argv)
    if getattr(args, "retry_mode_given", False) and not args.with_checker and not (args.rescore or args.score_only):
        raise SystemExit("--retry-mode only works with --with-checker.")
    weights = parse_weights(args.weights)
    price_file = load_prices(args.prices)
    prices = price_file["models"]

    if args.list_models:
        entries = get_catalog(args, prices)
        print(catalog.format_catalog(entries))
        print("\nUse --pick to choose from this list, or --models with the IDs you want.")
        print("'price n/a' means the model is not in prices.json. Its cost shows as n/a and the cost term "
              "is left out of the composite score.")
        return 0

    out_dir = args.out_dir or "results"
    if args.rescore:
        return rescore(args, prices)
    if args.score_only:
        rows = report.read_csv(os.path.join(out_dir, "rows.csv"))
        jpath = os.path.join(out_dir, "judge.csv")
        judge_rows = report.read_csv(jpath) if os.path.exists(jpath) else []
        floor = floor_for(args, read_run(out_dir))
        summary, notes, used = scoring.summarize(rows, judge_rows, prices, args.correctness, weights, floor)
        mock = any(str(r.get("mock")) == "1" for r in rows)
        md = report.summary_markdown(summary, notes, used, rows, mock)
        report.write_csv(os.path.join(out_dir, "summary.csv"), summary)
        report.write_csv(os.path.join(out_dir, "by_split.csv"), scoring.summarize_by_split(rows, prices))
        with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as fh:
            fh.write(md)
        run = read_run(out_dir)
        if run:
            run["min_accuracy"] = floor
            with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as fh:
                json.dump(run, fh, indent=2)
        print(md)
        return 0

    hidden = [x.strip() for x in args.hidden_columns.split(",") if x.strip()] if args.hidden_columns else None
    custom = bool(args.data or args.policy)
    task = load_task(config=args.task if custom else (args.task or FULL_TASK),
                     data=args.data, policy=args.policy, id_column=args.id_column,
                     label_column=args.label_column,
                     labels=args.labels.split(",") if args.labels else None,
                     answer_field=args.answer_field, hidden_columns=hidden, split_column=args.split_column)
    if args.dataset != "all":
        try:
            task = task.only_split(args.dataset)
        except ValueError as e:
            raise SystemExit(f"--dataset {args.dataset}: {e}")

    if args.models and args.pick:
        raise SystemExit("Use either --models or --pick, not both.")
    if args.pick:
        models = pick_interactively(get_catalog(args, prices))
        if not models:
            raise SystemExit("No models selected.")
    elif args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        models = list(price_file["contenders"])
        print("No models chosen. Using the default lineup from prices.json.")
    models = list(dict.fromkeys(models))
    if not confirm_many(len(models), args):
        return 1

    cases = select_cases(task, args.limit, args.per_split)
    est = estimate.estimate_run(task, models, prices, limit=args.limit, per_split=args.per_split,
                                judge=args.judge, judge_model=args.judge_model, with_checker=args.with_checker)
    if args.estimate or args.max_cost is not None:
        print(estimate.format_estimate(est) + "\n")
    if args.estimate:
        if args.max_cost is not None and est["total"]["high"] > args.max_cost:
            print(f"The high estimate ({est['total']['high']:.2f} USD) is above --max-cost {args.max_cost}.")
            return 1
        return 0
    if args.max_cost is not None and est["total"]["high"] > args.max_cost:
        print(f"Not running: the high estimate ({est['total']['high']:.2f} USD) is above --max-cost "
              f"{args.max_cost}. Use fewer cases or models, or raise --max-cost.")
        return 1
    if args.with_checker:
        from bakeoff.policy_check import build_checked_prompt as _prompt
    else:
        _prompt = build_prompt
    answer_key = {_prompt(task, c): task.label_of(c) for c in cases} if args.mock else None
    client = clients.runtime_client(args.region, args.mock, answer_key=answer_key, labels=task.labels,
                                    seed=args.seed, answer_field=task.answer_field)
    if args.mock:
        print(MOCK_BANNER + "\n")

    skipped = {}
    if args.check_access:
        for mid, res in runner.check_access(client, models).items():
            print(f"  access check {mid}: {res}")
            if res != "ok":
                skipped[mid] = res
        models = [m for m in models if m not in skipped]
        if not models:
            raise SystemExit("None of the selected models can be called. See the access check above.")

    no_price = [m for m in models if m not in prices]
    if no_price:
        print("No price in prices.json for: " + ", ".join(no_price)
              + ". Cost shows n/a and the cost term is left out of the composite score.")
    calls = len(models) * len(cases) + (len(cases) if args.judge else 0)
    print(f"Task: {task.name}. {len(models)} models x {len(cases)} cases"
          + (" + blind judge" if args.judge else "") + f" = about {calls} calls (plus any repair retries).")
    if not args.mock:
        t = est["total"]
        print(f"Estimated cost: low {t['low']:.2f}, expected {t['expected']:.2f}, high {t['high']:.2f} USD "
              "(see --estimate for the assumptions).")
    print("Models: " + ", ".join(models) + "\n")

    t0 = time.time()

    def progress(done, total, model_id, row):
        if row is None:
            print(f"  {model_id}: skipped")
        elif row["error"] and row["answer"] == "INVALID":
            print(f"  [{done}/{total}] {model_id} {row['case_id']}: {row['error'][:80]}")
        else:
            tag = "  (retry)" if row["repair_retry"] else ""
            print(f"  [{done}/{total}] {model_id} {row['case_id']}: {row['answer']} "
                  f"(label {row['label'] or '-'}) {row['latency_ms']} ms{tag}")

    cfg = runner.RunConfig(max_tokens=args.max_tokens, workers=args.workers, limit=args.limit,
                           per_split=args.per_split, with_checker=args.with_checker,
                           retry_mode=args.retry_mode or "facts")
    rows, answers, run_skipped = runner.run_bakeoff(client, task, models, prices, cfg, progress)
    for mid, why in run_skipped.items():
        print(f"skipped {mid}: {why}")
    skipped.update(run_skipped)
    models = [m for m in models if m not in run_skipped]
    if not rows:
        report.write_all(out_dir, [], {}, [], [], {}, skipped=skipped, mock=args.mock)
        raise SystemExit("No model produced results. Check model access in the Bedrock console.")

    judge_rows, judge_cost = [], None
    if args.judge:
        print(f"\nBlind judge: {args.judge_model}")
        judge_rows, judge_cost = judge.run_judge(client, task, cases, models, answers, prices,
                                                 args.judge_model, seed=args.seed)

    floor = args.min_accuracy if args.min_accuracy is not None else scoring.DEFAULT_MIN_ACCURACY
    if args.with_checker:
        summary, notes, used = scoring.summarize_checked(rows, prices, weights, floor, args.max_unsafe)
    else:
        summary, notes, used = scoring.summarize(rows, judge_rows, prices, args.correctness, weights, floor)
    split_counts = {s: sum(1 for c in cases if task.split_of(c) == s) for s in task.splits()}
    meta = {"task": task.name, "region": args.region, "models": models, "cases": len(cases),
            "splits": split_counts, "dataset": args.dataset,
            "max_tokens": args.max_tokens, "judge_model": args.judge_model if args.judge else None,
            "correctness": args.correctness, "weights_requested": weights, "weights_used": used,
            "min_accuracy": floor, "with_checker": bool(args.with_checker),
            "max_unsafe": args.max_unsafe if args.with_checker else None,
            "retry_mode": (args.retry_mode or "facts") if args.with_checker else None,
            "prices_source": price_file.get("source", ""), "seconds": round(time.time() - t0, 1)}
    md = report.write_all(out_dir, rows, answers, summary, notes, used, judge_rows, judge_cost,
                          skipped, args.mock, meta, prices)
    print("\n" + md)
    print(f"Results written to {out_dir}/ (summary.md, summary.csv, rows.csv"
          + (", judge.csv" if judge_rows else "") + ", answers.json, run.json)")
    return 0


def main(argv=None):
    try:
        return _main(argv)
    except clients.CredentialsSetupError as e:
        print("error: " + str(e), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
