"""Streamlit UI for the Bedrock model bake-off.

Run:  streamlit run app/streamlit_app.py
"""
import os
import tempfile

import pandas as pd
import streamlit as st

from bakeoff import catalog, clients, judge, report, runner, scoring
from bakeoff.mock import MOCK_BANNER
from bakeoff.paths import EXAMPLE_TASK
from bakeoff.pricing import NO_PRICE, load_prices
from bakeoff.task import build_prompt, load_task

st.set_page_config(page_title="Bedrock Model Bake-off", layout="wide")
st.title("Bedrock Model Bake-off")
st.caption("Run one labeled task across Amazon Bedrock models. Compare accuracy, true cost and latency. "
           "Pick the model to ship.")

price_file = load_prices()
prices = price_file["models"]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Setup")
    mock = st.toggle("Mock mode (no AWS calls)", value=True, key="mock",
                     help="Fake model list and fake answers. For trying the app without AWS credentials.")
    region = st.text_input("Bedrock Region", value="us-east-1", key="region")
    include_global = st.checkbox("Show global inference profiles", value=True)

    st.header("Task")
    source = st.radio("Cases", ["Bundled example: card disputes", "Upload my own CSV"], key="source")
    task, task_error = None, None
    try:
        if source.startswith("Bundled"):
            task = load_task(config=EXAMPLE_TASK)
        else:
            data_file = st.file_uploader("Cases CSV", type=["csv"])
            policy_file = st.file_uploader("Policy or instructions file", type=["md", "txt"])
            id_col = st.text_input("ID column (blank = row number)", value="")
            label_col = st.text_input("Label column (blank = no labels)", value="label")
            labels_text = st.text_input("Allowed answers, comma separated (blank = from label column)")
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
    if task:
        st.write(f"{len(task.cases)} cases. Answers: {', '.join(task.labels)}")
        limit = st.number_input("Cases to run (0 = all)", min_value=0, max_value=len(task.cases), value=0)
    else:
        limit = 0
    workers = st.slider("Parallel cases per model", 1, 8, 4)
    max_tokens = st.number_input("maxTokens", min_value=256, max_value=65536, value=8192, step=256,
                                 help="Same for every model. The Amazon Ergo model card recommends 8192 or more.")

    st.header("Scoring")
    use_judge = st.checkbox("Blind judge", value=False, help="One extra call per case.")
    judge_model = st.text_input("Judge model", value=judge.DEFAULT_JUDGE, disabled=not use_judge)
    correctness = st.radio("Correctness term", ["accuracy", "judge"], horizontal=True,
                           help="Exact match against labels, or the judge average / 10.")
    w_c = st.slider("Weight: correctness", 0.0, 1.0, 0.6, 0.05)
    w_k = st.slider("Weight: cost", 0.0, 1.0, 0.2, 0.05)
    w_l = st.slider("Weight: latency", 0.0, 1.0, 0.2, 0.05)

if mock:
    st.warning(MOCK_BANNER)


# ---------------------------------------------------------------- models
@st.cache_data(ttl=600, show_spinner="Listing Bedrock models...")
def load_catalog(region, mock, include_global):
    control = clients.control_client(region, mock)
    return catalog.discover(control, region, prices, include_global)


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

st.subheader("1. Choose models")
st.write(f"{len(entries)} callable text models in {region}, grouped by company. "
         "'price n/a' means the model is not in prices.json, so its cost is not scored.")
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

st.write(f"**Selected ({len(selected)}):** " + (", ".join(selected) or "none"))
if len(selected) > catalog.SOFT_MODEL_CAP:
    st.warning(f"{len(selected)} models selected. Every model runs every case, so cost and time grow "
               f"with each model. {catalog.SOFT_MODEL_CAP} or fewer is a good size.")

client = None
if task:
    cases = task.cases[: int(limit)] if limit else task.cases
    answer_key = {build_prompt(task, c): task.label_of(c) for c in cases} if mock else None
    try:
        client = clients.runtime_client(region, mock, answer_key=answer_key, labels=task.labels,
                                        answer_field=task.answer_field)
    except clients.CredentialsSetupError as e:
        st.error(str(e))
        st.stop()

c1, c2 = st.columns([1, 3])
if c1.button("Check access", disabled=not (selected and client)):
    res = runner.check_access(client, selected)
    st.session_state["access"] = res
if "access" in st.session_state:
    bad = {m: r for m, r in st.session_state["access"].items() if r != "ok"}
    ok = [m for m, r in st.session_state["access"].items() if r == "ok"]
    if ok:
        st.success("Callable: " + ", ".join(ok))
    for m, r in bad.items():
        st.error(f"{m}: {r}")

# ---------------------------------------------------------------- run
st.subheader("2. Run")
if task:
    n_calls = len(selected) * len(cases) + (len(cases) if use_judge else 0)
    st.write(f"{len(selected)} models x {len(cases)} cases"
             + (" + blind judge" if use_judge else "") + f" = about {n_calls} calls.")
run = st.button("Run bake-off", type="primary", key="run", disabled=not (selected and task))

if run:
    weights = {"correctness": w_c, "cost": w_k, "latency": w_l}
    if sum(weights.values()) <= 0:
        st.error("At least one weight must be above 0.")
        st.stop()
    bar = st.progress(0.0, text="Starting...")

    def progress(done, total, model_id, row):
        bar.progress(min(1.0, done / max(1, total)), text=f"{model_id}: {done}/{total}")

    cfg = runner.RunConfig(max_tokens=int(max_tokens), workers=workers, limit=int(limit) or None)
    rows, answers, skipped = runner.run_bakeoff(client, task, selected, prices, cfg, progress)
    ran = [m for m in selected if m not in skipped]
    judge_rows, judge_cost = [], None
    if use_judge and rows:
        bar.progress(1.0, text="Blind judge...")
        judge_rows, judge_cost = judge.run_judge(client, task, cases, ran, answers, prices, judge_model)
    summary, notes, used = scoring.summarize(rows, judge_rows, prices, correctness, weights)
    md = report.summary_markdown(summary, notes, used, rows, mock, skipped, judge_cost, task.name, region)
    st.session_state["result"] = dict(rows=rows, summary=summary, notes=notes, used=used, skipped=skipped,
                                      md=md, judge_rows=judge_rows, mock=mock)
    bar.empty()

# ---------------------------------------------------------------- results
res = st.session_state.get("result")
if res:
    st.subheader("3. Results")
    if res["mock"]:
        st.warning(MOCK_BANNER)
    if res["summary"]:
        st.success(scoring.verdict(res["summary"], res["mock"]))
    for n in res["notes"]:
        st.info(n)
    for m, why in res["skipped"].items():
        st.error(f"Skipped {m}: {why}")
    df = pd.DataFrame(res["summary"])
    if not df.empty:
        st.dataframe(df, use_container_width=True, hide_index=True)
        charts = st.columns(3)
        acc = df[df["accuracy"] != ""][["model_id", "accuracy"]]
        if not acc.empty:
            charts[0].write("Exact match accuracy")
            charts[0].bar_chart(acc.astype({"accuracy": float}).set_index("model_id"))
        cost = df[df["true_cost_usd"] != NO_PRICE][["model_id", "true_cost_usd"]]
        if not cost.empty:
            charts[1].write("True cost (USD, all cases)")
            charts[1].bar_chart(cost.astype({"true_cost_usd": float}).set_index("model_id"))
        lat = df[df["latency_p50_ms"] != ""][["model_id", "latency_p50_ms", "latency_p95_ms"]]
        if not lat.empty:
            charts[2].write("Latency p50 and p95 (ms)")
            charts[2].bar_chart(lat.astype({"latency_p50_ms": float, "latency_p95_ms": float})
                                .set_index("model_id"), stack=False)
        with st.expander("Every case"):
            st.dataframe(pd.DataFrame(res["rows"]), use_container_width=True, hide_index=True)
        d1, d2, d3 = st.columns(3)
        d1.download_button("summary.md", res["md"], "summary.md")
        d2.download_button("summary.csv", df.to_csv(index=False), "summary.csv")
        d3.download_button("rows.csv", pd.DataFrame(res["rows"]).to_csv(index=False), "rows.csv")
