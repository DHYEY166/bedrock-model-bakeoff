"""Streamlit app for the Bedrock model bake-off.

Run from the repo root so the theme in .streamlit/config.toml is picked up:
    streamlit run app/streamlit_app.py
"""
import os
import tempfile
import time
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from bakeoff import catalog, clients, estimate, judge, report, runner, scoring
from bakeoff import results as R
from bakeoff.mock import MOCK_BANNER
from bakeoff.paths import EXAMPLE_RESULTS, FULL_TASK
from bakeoff.pricing import NO_PRICE, load_prices
from bakeoff.task import build_prompt, load_task, select_cases
from bakeoff.ui import charts, theme
from bakeoff.ui import components as ui

P = theme.PALETTE
LATEST = "Latest run in this app"
SAMPLE = "Sample (mock data)"

st.set_page_config(page_title="Model bake-off", layout="wide", initial_sidebar_state="collapsed")
st.markdown(theme.style_tag(), unsafe_allow_html=True)
st.markdown(ui.page_header(
    "Model bake-off",
    "Run one labeled task across Amazon Bedrock models. Compare accuracy, true cost and latency, then pick the "
    "model to ship."), unsafe_allow_html=True)

price_file = load_prices()
prices = price_file["models"]

tab_results, tab_run = st.tabs(["Results", "Run a bake-off"])


# ================================================================== results
@st.cache_data(show_spinner=False)
def load_results_cached(path, stamp):
    return R.load_results(path)


def stamp_of(path):
    # rows.csv changes on a new run. run.json changes on a rescore (for example a new accuracy floor).
    stamps = []
    for name in ("rows.csv", "run.json", "summary.csv"):
        f = Path(path) / name
        stamps.append(f.stat().st_mtime if f.exists() else 0.0)
    return (str(Path(path).resolve()), tuple(stamps))


def source_options():
    opts = {}
    if st.session_state.get("latest_dir") and (Path(st.session_state["latest_dir"]) / "rows.csv").exists():
        opts[LATEST] = st.session_state["latest_dir"]
    for d in R.find_result_dirs():
        opts.setdefault(d.label, d.path)
    custom = (st.session_state.get("custom_dir") or "").strip()
    if custom and (Path(custom) / "rows.csv").exists():
        opts[f"{Path(custom).name} (opened)"] = custom
    if opts or st.session_state.get("sample"):
        opts[SAMPLE] = str(EXAMPLE_RESULTS)
    return opts


def leaderboard_frame(board, splits):
    rows = []
    for b in board:
        row = {"Rank": b["rank"], "Model": b["name"], "Score": b["composite"],
               "Accuracy (%)": None if b["accuracy"] is None else b["accuracy"] * 100}
        for s in splits:
            v = b.get(f"accuracy_{s}")
            row[f"{s.capitalize()} (%)"] = None if v is None else v * 100
        row.update({"Judge (0-10)": b["judge"],
                    "JSON valid (%)": None if b["json_valid"] is None else b["json_valid"] * 100,
                    "Cost per 1k": b["cost_per_1k"], "p50 (ms)": b["p50"]})
        rows.append(row)
    frame = pd.DataFrame(rows)
    for col in frame.columns:
        if col != "Model":
            frame[col] = pd.to_numeric(frame[col])
    return frame.dropna(axis=1, how="all")


def leaderboard_config(splits):
    cfg = {
        "Rank": st.column_config.NumberColumn("#", format="%d", width="small"),
        "Model": st.column_config.TextColumn("Model", width="medium"),
        "Score": st.column_config.NumberColumn("Score", format="%.3f", width="small",
                                              help="Composite: 0.6 correctness, 0.2 cost, 0.2 latency by default"),
        "Accuracy (%)": st.column_config.ProgressColumn("Accuracy (%)", min_value=0, max_value=100, format="%.1f",
                                                        width="medium"),
        "Judge (0-10)": st.column_config.NumberColumn("Judge (0-10)", format="%.1f"),
        "JSON valid (%)": st.column_config.NumberColumn("JSON valid (%)", format="%.0f",
                                                        help="Valid JSON on the first try"),
        "Cost per 1k": st.column_config.NumberColumn("Cost per 1k cases", format="$%.2f"),
        "p50 (ms)": st.column_config.NumberColumn("p50 (ms)", format="%d"),
    }
    for s in splits:
        cfg[f"{s.capitalize()} (%)"] = st.column_config.NumberColumn(f"{s.capitalize()} (%)", format="%.1f")
    return cfg


def highlight_winner(frame):
    css = pd.DataFrame("", index=frame.index, columns=frame.columns)
    css.loc[frame["Rank"] == 1, :] = f"background-color: {P['accent_soft']}"
    return css


def floor_label(floor):
    return scoring.floor_percent(floor)


def leaderboard_notes(board, floor):
    """Text for the floor column: blank when a model passes, the marker when it does not."""
    if floor <= 0:
        return ["" for _ in board]
    return [f"below {floor_label(floor)} floor" if b.get("below_floor") else "" for b in board]


def gray_below_floor(frame):
    css = pd.DataFrame("", index=frame.index, columns=frame.columns)
    if "Floor" in frame.columns:
        css.loc[frame["Floor"] != "", :] = f"color: {P['ink_faint']}"
    if "Rank" in frame.columns:
        winner = (frame["Rank"] == 1)
        if "Floor" in frame.columns:
            winner &= frame["Floor"] == ""
        css.loc[winner, :] = f"background-color: {P['accent_soft']}"
    return css


def color_matrix(frame, models):
    css = pd.DataFrame("", index=frame.index, columns=frame.columns)
    for m in models:
        ok = frame[m] == frame["Expected"]
        css.loc[ok, m] = f"background-color: {P['success_soft']}; color: {P['success']}"
        css.loc[~ok, m] = f"background-color: {P['danger_soft']}; color: {P['danger']}"
    return css


def show_frame(frame, styler=None, config=None, height=None):
    kwargs = {"hide_index": True, "width": "stretch"}
    if config:
        kwargs["column_config"] = config
    if height:
        kwargs["height"] = height
    st.dataframe(styler if styler is not None else frame, **kwargs)


def render_results(r):
    board = R.leaderboard(r)
    k = R.kpis(r)
    run = r.run
    floor = r.min_accuracy
    scored_any = any(b["composite"] is not None for b in board)
    chips = []
    if run.get("region"):
        chips.append(run["region"])
    chips.append(f"{len(r.summary)} models")
    split_counts = run.get("splits") or {}
    if split_counts:
        chips.append(" + ".join(f"{n} {s}" for s, n in split_counts.items()))
    else:
        chips.append(f"{r.case_count} cases")
    if run.get("judge_model"):
        chips.append(f"blind judge: {R.display_name(run['judge_model'])}")
    st.markdown(ui.chips(chips), unsafe_allow_html=True)
    if r.mock:
        st.warning(MOCK_BANNER)

    if not k and scored_any:
        st.warning(R.verdict_text(r))
    elif not k:
        st.info("No model in this run has a score yet. See the run notes below.")
    else:
        win = k["winner"]
        cols = st.columns(4)
        splits_txt = " | ".join(f"{s} {ui.fmt_pct(v, 0)}" for s, v in k["winner_splits"].items() if v is not None)
        cols[0].markdown(ui.kpi_card("Recommended model", win["name"],
                                     f"{win['provider']}. Score {win['composite']:.3f}", "accent"),
                         unsafe_allow_html=True)
        best = k["best_accuracy"]
        acc_sub = splits_txt or f"{r.case_count} labeled cases"
        if best and best["model_id"] != win["model_id"] and best["accuracy"] is not None and k["accuracy"] is not None \
                and best["accuracy"] > k["accuracy"]:
            acc_sub += f". Best: {best['name']} {ui.fmt_pct(best['accuracy'])}"
        cols[1].markdown(ui.kpi_card("Accuracy", ui.fmt_pct(k["accuracy"]), acc_sub), unsafe_allow_html=True)
        cheap = k["cheapest"]
        cost_sub = f"{ui.fmt_usd(k['cost_total'])} for {r.case_count} cases"
        if cheap and cheap["model_id"] != win["model_id"]:
            cost_sub += f". Cheapest: {cheap['name']} {ui.fmt_usd(cheap['cost_per_1k'])}"
        cols[2].markdown(ui.kpi_card("Cost per 1,000 cases", ui.fmt_usd(k["cost_per_1k"]), cost_sub),
                         unsafe_allow_html=True)
        fast = k["fastest"]
        lat_sub = f"p95 {ui.fmt_ms(k['latency_p95_ms'])}"
        if fast and fast["model_id"] != win["model_id"]:
            lat_sub += f". Fastest: {fast['name']} {ui.fmt_ms(fast['p50'])}"
        cols[3].markdown(ui.kpi_card("Median latency", ui.fmt_ms(k["latency_p50_ms"]), lat_sub),
                         unsafe_allow_html=True)
        st.success(R.verdict_text(r))

    # ---------------------------------------------------------- leaderboard
    if floor > 0:
        lb_sub = (f"Models with at least {floor_label(floor)} exact match accuracy come first, ranked by the "
                  f"composite score. The recommended model is tinted. Models below the {floor_label(floor)} "
                  "accuracy floor are listed after them, grayed out, and cannot be picked to ship.")
    else:
        lb_sub = "Ranked by the composite score. The recommended model is tinted."
    st.markdown(ui.section("Leaderboard", lb_sub), unsafe_allow_html=True)
    frame = leaderboard_frame(board, r.splits)
    if not frame.empty and floor > 0:
        frame["Floor"] = leaderboard_notes(board, floor)
        under = [b["name"] for b in board if b.get("below_floor")]
        if under:
            st.markdown('<p class="small-note">Below the ' + floor_label(floor) + ' accuracy floor: '
                        + escape(", ".join(under)) + ' (marked "below ' + floor_label(floor) + ' floor").</p>',
                        unsafe_allow_html=True)
    if not frame.empty:
        try:
            styler = frame.style.apply(gray_below_floor, axis=None)
        except ImportError:
            styler = None
        cfg = leaderboard_config(r.splits)
        cfg["Floor"] = st.column_config.TextColumn("Floor", help="Models under the accuracy floor cannot be picked")
        show_frame(frame, styler, cfg, height=min(460, 38 + 35 * len(frame)))
    else:
        st.info("No models to show.")

    # ---------------------------------------------------------- charts
    if board:
        st.markdown(ui.section("Accuracy, cost and speed",
                               "Higher means more accurate, further left means cheaper, a bigger bubble means slower."),
                    unsafe_allow_html=True)
        c1, c2 = st.columns([3, 2])
        trade = charts.tradeoff_chart(board)
        lat = charts.latency_chart(board)
        if trade is not None:
            c1.altair_chart(trade, width="stretch")
        else:
            c1.info("No cost data to plot. Add prices to prices.json and run --score-only.")
        if lat is not None:
            c2.altair_chart(lat, width="stretch")
            c2.markdown('<span class="small-note">Dark bar: median (p50). Light bar: 95th percentile (p95).</span>',
                        unsafe_allow_html=True)

    # ---------------------------------------------------------- splits
    split_rows = R.per_split(r)
    if len(r.splits) >= 2 and split_rows:
        st.markdown(ui.section("Original and holdout cases",
                               "The holdout cases were not used to write the policy. A big drop there means the "
                               "model leans on the original cases."), unsafe_allow_html=True)
        c1, c2 = st.columns([3, 2])
        chart = charts.split_chart(split_rows)
        if chart is not None:
            c1.altair_chart(chart, width="stretch")
        order = [b["model_id"] for b in board]
        table = []
        for mid in order:
            row = {"Model": R.display_name(mid)}
            vals = {x["split"]: x["accuracy"] for x in split_rows if x["model_id"] == mid}
            for s in r.splits:
                row[f"{s.capitalize()} (%)"] = None if vals.get(s) is None else vals[s] * 100
            a, b = vals.get(r.splits[0]), vals.get(r.splits[-1])
            row["Change (pts)"] = None if a is None or b is None else (b - a) * 100
            table.append(row)
        cfg = {f"{s.capitalize()} (%)": st.column_config.NumberColumn(f"{s.capitalize()} (%)", format="%.1f")
               for s in r.splits}
        cfg["Change (pts)"] = st.column_config.NumberColumn("Change (pts)", format="%+.1f")
        with c2:
            show_frame(pd.DataFrame(table), config=cfg, height=min(420, 38 + 35 * len(table)))

    # ---------------------------------------------------------- case explorer
    st.markdown(ui.section("Case explorer", "Every case and what each model answered. Green matches the "
                                            "expected answer, red does not."), unsafe_allow_html=True)
    if "matrix_split" in st.session_state and st.session_state["matrix_split"] not in ["all"] + r.splits:
        del st.session_state["matrix_split"]
    f1, f2, f3 = st.columns([2, 2, 3])
    split = f1.radio("Split", ["all"] + r.splits, horizontal=True, key="matrix_split")
    only_misses = f2.toggle("Only cases with a miss", key="matrix_misses")
    query = f3.text_input("Find a case ID", key="matrix_query", placeholder="for example H-2007")
    matrix = R.case_matrix(r, split=split, only_misses=only_misses, query=query)
    models = [b["model_id"] for b in board]
    names = [R.display_name(m) for m in models]
    if matrix:
        data = []
        for m in matrix:
            row = {"Case": m["case_id"], "Split": m["split"], "Expected": m["label"], "Misses": m["misses"]}
            for mid, nm in zip(models, names):
                row[nm] = (m["answers"].get(mid) or {}).get("answer", "")
            data.append(row)
        mframe = pd.DataFrame(data)
        st.caption(f"Showing {len(matrix)} of {r.case_count} cases.")
        show_frame(mframe, mframe.style.apply(color_matrix, models=names, axis=None),
                   {"Misses": st.column_config.NumberColumn("Misses", format="%d", width="small")},
                   height=min(520, 38 + 35 * len(mframe)))

        ids = [m["case_id"] for m in matrix]
        if st.session_state.get("case_pick") not in ids:
            st.session_state.pop("case_pick", None)
        pick = st.selectbox("Open a case", ids, key="case_pick")
        render_case(r, pick)
    else:
        st.info("No cases match these filters.")

    # ---------------------------------------------------------- notes and files
    notes = list(r.notes) + [f"Skipped {m}: {why}" for m, why in r.skipped.items()]
    if notes:
        with st.expander(f"Run notes ({len(notes)})"):
            for n in notes:
                st.markdown(f"- {n}")
    if r.files:
        st.markdown(ui.section("Files", f"Saved in {r.path}"), unsafe_allow_html=True)
        cols = st.columns(max(1, min(4, len(r.files))))
        for i, (name, path) in enumerate(r.files.items()):
            if name in ("summary.md", "summary.csv", "rows.csv", "by_split.csv"):
                cols[i % len(cols)].download_button(name, Path(path).read_bytes(), name, key=f"dl_{name}")
    st.markdown(f'<p class="small-note" style="margin-top:1.5rem">Prices: {escape(price_file["tier"])} list '
                f'prices in {escape(price_file["region"])}, retrieved {escape(price_file["retrieved_at"])}. '
                'Costs are computed from the tokens each call used. Check Cost Explorer for the bill.</p>',
                unsafe_allow_html=True)


def render_case(r, case_id):
    detail = R.case_detail(r, case_id)
    if not detail:
        return
    label = detail[0]["label"]
    left, right = st.columns([2, 3])
    case_fields = R.case_input(case_id)
    why = R.case_rationale(case_id)
    html = [ui.field("Case", case_id), '<div class="field-label">Expected answer</div>',
            f'<div class="field-value">{ui.tag(label or "none", "label")}</div>']
    if why:
        html.append(ui.field("Why (hand written, never sent to a model)", why))
    if case_fields:
        for key, value in case_fields.items():
            if key != "dispute_id":
                html.append(ui.field(key.replace("_", " "), value))
    else:
        html.append('<div class="small-note">The case text is not stored in the results folder.</div>')
    left.markdown('<div class="panel">' + "".join(html) + "</div>", unsafe_allow_html=True)
    rows = []
    for d in sorted(detail, key=lambda x: (x["match"], x["name"])):
        rows.append({"Model": d["name"], "Answer": d["answer"], "Result": "Match" if d["match"] else "Miss",
                     "Latency (ms)": d["latency_ms"], "Cost": d["cost_usd"], "Judge": d["judge_score"],
                     "Retry": "yes" if d["retry"] else ""})
    frame = pd.DataFrame(rows)

    def color_result(f):
        css = pd.DataFrame("", index=f.index, columns=f.columns)
        css.loc[f["Result"] == "Match", "Result"] = f"background-color: {P['success_soft']}; color: {P['success']}"
        css.loc[f["Result"] == "Miss", "Result"] = f"background-color: {P['danger_soft']}; color: {P['danger']}"
        return css

    with right:
        show_frame(frame, frame.style.apply(color_result, axis=None),
                   {"Latency (ms)": st.column_config.NumberColumn("Latency (ms)", format="%d"),
                    "Cost": st.column_config.NumberColumn("Cost", format="$%.5f"),
                    "Judge": st.column_config.NumberColumn("Judge", format="%.1f")},
                   height=min(420, 38 + 35 * len(frame)))
        with st.expander("Raw replies"):
            for d in detail:
                st.caption(d["name"] + (" (" + d["error"] + ")" if d["error"] else ""))
                st.code(d["raw"][:3000] or "(no reply)", language="json")


with tab_results:
    if "source_request" in st.session_state:
        st.session_state["source"] = st.session_state.pop("source_request")
    opts = source_options()
    if not opts:
        st.markdown(ui.empty_state(
            "No results yet",
            "This app reads the files a bake-off writes (rows.csv, summary.csv and the others). Run one from the "
            "next tab, or from the terminal, and it will show up here.",
            ["bakeoff --estimate --judge        # what the full run will cost, no AWS call",
             "bakeoff --models us.amazon.ergo-1.0,openai.gpt-oss-120b-1:0 --judge --per-split 3   # small smoke test",
             "bakeoff --judge --out-dir results/full-run                                         # the full run"]),
            unsafe_allow_html=True)
        if st.button("Load sample results", key="load_sample", type="primary",
                     help="A mock run with fake answers, to see how the app looks."):
            st.session_state["sample"] = True
            st.session_state["source_request"] = SAMPLE
            st.rerun()
    else:
        if st.session_state.get("source") not in opts:
            st.session_state.pop("source", None)
        s1, s2 = st.columns([2, 3])
        choice = s1.selectbox("Results", list(opts), key="source")
        s2.text_input("Open a results folder", key="custom_dir", placeholder="path/to/results/run-name",
                      help="A folder that contains rows.csv")
        path = opts[choice]
        try:
            res = load_results_cached(path, stamp_of(path))
            res.source = choice
        except R.ResultsNotFound:
            st.error(f"No rows.csv in {path}.")
            res = None
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read {path}: {e}")
            res = None
        if res:
            render_results(res)


# ================================================================== run
with tab_run:
    if st.session_state.get("flash"):
        st.info(st.session_state.pop("flash"))
    st.markdown(ui.section("Setup", "Mock mode needs no AWS account. Live runs use your AWS credentials and "
                                    "the Region below."), unsafe_allow_html=True)
    a1, a2, a3 = st.columns([2, 1, 2])
    mock = a1.toggle("Mock mode (no AWS calls)", value=True, key="mock",
                     help="Fake model list and fake answers. For trying the app without AWS credentials.")
    region = a2.text_input("Bedrock Region", value="us-east-1", key="region")
    include_global = a3.checkbox("Show global inference profiles", value=True)
    if mock:
        st.warning(MOCK_BANNER)

    st.markdown(ui.section("Task"), unsafe_allow_html=True)
    source = st.radio("Cases", ["Bundled example: card disputes", "Upload my own CSV"], key="task_source",
                      horizontal=True, label_visibility="collapsed")
    task, task_error, dataset = None, None, "all"
    try:
        if source.startswith("Bundled"):
            full = load_task(config=FULL_TASK)
            dataset = st.radio("Dispute cases", ["all", "original", "holdout"], horizontal=True, key="dataset",
                               format_func=lambda s: {"all": "All 74 cases", "original": "Original 40",
                                                      "holdout": "Holdout 34"}[s])
            task = full if dataset == "all" else full.only_split(dataset)
        else:
            data_file = st.file_uploader("Cases CSV", type=["csv"])
            policy_file = st.file_uploader("Policy or instructions file", type=["md", "txt"])
            u1, u2, u3 = st.columns(3)
            id_col = u1.text_input("ID column (blank = row number)", value="")
            label_col = u2.text_input("Label column (blank = no labels)", value="label")
            labels_text = u3.text_input("Allowed answers, comma separated (blank = from label column)")
            if data_file and policy_file:
                tmp = tempfile.mkdtemp()
                dpath, ppath = os.path.join(tmp, "cases.csv"), os.path.join(tmp, "policy.md")
                with open(dpath, "wb") as fh:
                    fh.write(data_file.getvalue())
                with open(ppath, "wb") as fh:
                    fh.write(policy_file.getvalue())
                task = load_task(data=dpath, policy=ppath, id_column=id_col or None,
                                 label_column=label_col or "",
                                 labels=labels_text.split(",") if labels_text.strip() else None,
                                 name=data_file.name)
    except Exception as e:  # noqa: BLE001
        task_error = str(e)
    if task_error:
        st.error(task_error)
    limit, per_split = 0, False
    if task:
        st.caption(f"{len(task.cases)} cases. Answers: {', '.join(task.labels)}")
        n1, n2, n3, n4 = st.columns(4)
        limit = n1.number_input("Cases to run (0 = all)", min_value=0, max_value=len(task.cases), value=0)
        per_split = n2.checkbox("First N of each split", disabled=not task.splits(),
                                help="With a limit set, take that many cases from every split.")
        workers = n3.slider("Parallel cases per model", 1, 8, 4)
        max_tokens = n4.number_input("maxTokens", min_value=256, max_value=65536, value=8192, step=256,
                                     help="Same for every model. The Amazon Ergo model card recommends 8192 or more.")
    else:
        workers, max_tokens = 4, 8192

    st.markdown(ui.section("Scoring"), unsafe_allow_html=True)
    b1, b2, b3 = st.columns([1, 2, 2])
    use_judge = b1.checkbox("Blind judge", value=False, help="One extra call per case.")
    judge_model = b2.text_input("Judge model", value=judge.DEFAULT_JUDGE, disabled=not use_judge)
    correctness = b3.radio("Correctness term", ["accuracy", "judge"], horizontal=True,
                           help="Exact match against labels, or the judge average / 10.")
    w1, w2, w3 = st.columns(3)
    w_c = w1.slider("Weight: correctness", 0.0, 1.0, 0.6, 0.05)
    w_k = w2.slider("Weight: cost", 0.0, 1.0, 0.2, 0.05)
    w_l = w3.slider("Weight: latency", 0.0, 1.0, 0.2, 0.05)

    @st.cache_data(ttl=600, show_spinner="Listing Bedrock models...")
    def load_catalog(region, mock, include_global):
        control = clients.control_client(region, mock)
        return catalog.discover(control, region, prices, include_global)

    st.markdown(ui.section("Models"), unsafe_allow_html=True)
    try:
        entries, warning = load_catalog(region, mock, include_global)
    except catalog.DiscoveryError as e:
        st.error(f"Could not list models: {e}. Check AWS credentials and the IAM permissions "
                 "bedrock:ListFoundationModels and bedrock:ListInferenceProfiles.")
        st.stop()
    except clients.CredentialsSetupError as e:
        st.error(str(e))
        st.stop()
    if warning:
        st.warning(warning)

    st.caption(f"{len(entries)} callable text models in {region}, grouped by company. "
               "'price n/a' means the model is not in prices.json, so its cost is not scored. "
               "The default lineup is pre-selected.")
    defaults = set(price_file["contenders"])
    by_id = {e["id"]: e for e in entries}

    def label_of(mid):
        e = by_id[mid]
        return f"{e['name']}  |  {mid}  |  {e['how']}" + ("" if e["price_known"] else "  |  price n/a")

    selected = []
    groups = catalog.group_by_company(entries)
    cols = st.columns(2)
    for i, (company, items) in enumerate(groups.items()):
        with cols[i % 2].expander(f"{company} ({len(items)})", expanded=any(e["id"] in defaults for e in items)):
            ids = [e["id"] for e in items]
            whole = st.checkbox(f"All {company} models", key=f"all_{company}")
            picked = st.multiselect(company, ids, default=[m for m in ids if m in defaults],
                                    format_func=label_of, key=f"sel_{company}", label_visibility="collapsed")
            selected += ids if whole else picked

    typed = st.text_input("Or type a selection (numbers, ranges, company names or IDs, as in the CLI)",
                          key="typed", help="Example: 1,3-5,Meta")
    if typed.strip():
        extra, problems = catalog.parse_selection(typed, entries)
        for p in problems:
            st.error(p)
        selected += extra
    selected = list(dict.fromkeys(selected))
    st.markdown(f"**Selected ({len(selected)}):** " + (", ".join(selected) or "none"))
    if len(selected) > catalog.SOFT_MODEL_CAP:
        st.warning(f"{len(selected)} models selected. Every model runs every case, so cost and time grow "
                   f"with each model. {catalog.SOFT_MODEL_CAP} or fewer is a good size.")

    client, cases = None, []
    if task:
        cases = select_cases(task, int(limit) or None, int(limit) if per_split and limit else None)
        answer_key = {build_prompt(task, c): task.label_of(c) for c in cases} if mock else None
        try:
            client = clients.runtime_client(region, mock, answer_key=answer_key, labels=task.labels,
                                            answer_field=task.answer_field)
        except clients.CredentialsSetupError as e:
            st.error(str(e))
            st.stop()

    if st.button("Check access", disabled=not (selected and client)):
        st.session_state["access"] = runner.check_access(client, selected)
    if "access" in st.session_state:
        bad = {m: r_ for m, r_ in st.session_state["access"].items() if r_ != "ok"}
        ok = [m for m, r_ in st.session_state["access"].items() if r_ == "ok"]
        if ok:
            st.success("Callable: " + ", ".join(ok))
        for m, r_ in bad.items():
            st.error(f"{m}: {r_}")

    st.markdown(ui.section("Run"), unsafe_allow_html=True)
    if task and selected:
        est = estimate.estimate_run(task, selected, prices, limit=int(limit) or None,
                                    per_split=int(limit) if per_split and limit else None,
                                    judge=use_judge, judge_model=judge_model)
        n_calls = len(selected) * len(cases) + (len(cases) if use_judge else 0)
        t = est["total"]
        e1, e2, e3 = st.columns(3)
        e1.markdown(ui.kpi_card("Calls", f"{n_calls:,}", f"{len(selected)} models x {len(cases)} cases"
                                + (" + blind judge" if use_judge else "")), unsafe_allow_html=True)
        e2.markdown(ui.kpi_card("Estimated cost", ui.fmt_usd(t["expected"]),
                                f"Range {ui.fmt_usd(t['low'])} to {ui.fmt_usd(t['high'])}"
                                + (f". No price for {len(est['unpriced'])} model(s)" if est["unpriced"] else "")),
                    unsafe_allow_html=True)
        e3.markdown(ui.kpi_card("Estimate basis", "List prices", "Token counts are assumptions. See bakeoff "
                                "--estimate for the numbers used."), unsafe_allow_html=True)
    run = st.button("Run bake-off", type="primary", key="run", disabled=not (selected and task))

    if run:
        weights = {"correctness": w_c, "cost": w_k, "latency": w_l}
        if sum(weights.values()) <= 0:
            st.error("At least one weight must be above 0.")
            st.stop()
        bar = st.progress(0.0, text="Starting...")

        def progress(done, total, model_id, row):
            bar.progress(min(1.0, done / max(1, total)), text=f"{model_id}: {done}/{total}")

        cfg = runner.RunConfig(max_tokens=int(max_tokens), workers=workers, limit=int(limit) or None,
                               per_split=int(limit) if per_split and limit else None)
        rows, answers, skipped = runner.run_bakeoff(client, task, selected, prices, cfg, progress)
        ran = [m for m in selected if m not in skipped]
        judge_rows, judge_cost = [], None
        if use_judge and rows:
            bar.progress(1.0, text="Blind judge...")
            judge_rows, judge_cost = judge.run_judge(client, task, cases, ran, answers, prices, judge_model)
        summary, notes, used = scoring.summarize(rows, judge_rows, prices, correctness, weights)
        meta = {"task": task.name, "region": region, "models": ran, "cases": len(cases),
                "splits": {s: sum(1 for c in cases if task.split_of(c) == s) for s in task.splits()},
                "max_tokens": int(max_tokens), "judge_model": judge_model if use_judge else None,
                "correctness": correctness, "weights_requested": weights, "weights_used": used,
                "prices_source": price_file.get("source", ""), "min_accuracy": scoring.DEFAULT_MIN_ACCURACY}
        out_dir = (tempfile.mkdtemp(prefix="bakeoff-") if mock
                   else os.path.join(R.results_base_dir(), time.strftime("ui-%Y%m%d-%H%M%S")))
        report.write_all(out_dir, rows, answers, summary, notes, used, judge_rows, judge_cost, skipped, mock, meta,
                         prices)
        st.session_state["latest_dir"] = out_dir
        st.session_state["source_request"] = LATEST
        st.session_state["flash"] = f"Run finished and saved to {out_dir}. Open the Results tab to see it."
        bar.empty()
        st.rerun()
