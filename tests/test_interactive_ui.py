"""The interactive results and run screens, through streamlit.testing."""
import shutil
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from bakeoff import explore  # noqa: E402
from bakeoff import results as R  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "full_run_74"
APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
QWEN = "qwen.qwen3-32b-v1:0"
GPT120 = "openai.gpt-oss-120b-1:0"


def open_app(tmp_path, monkeypatch):
    shutil.copytree(FIXTURE, tmp_path / "results" / "full-run")
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=90).run()
    assert not at.exception
    return at


def shown(at):
    return " ".join(s.value for s in at.success) + " ".join(w.value for w in at.warning) \
        + "\n".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)


def test_what_if_floor_slider_reranks_and_reset_restores(tmp_path, monkeypatch):
    at = open_app(tmp_path, monkeypatch)
    assert at.slider(key="wi_floor").value == 90
    at.slider(key="wi_floor").set_value(0).run()
    assert not at.exception
    assert "Ship: " + QWEN in " ".join(s.value for s in at.success)
    at.button(key="wi_reset").click().run()
    assert at.slider(key="wi_floor").value == 90
    assert "Ship: " + GPT120 in " ".join(s.value for s in at.success)


def test_what_if_weights_change_the_pick(tmp_path, monkeypatch):
    at = open_app(tmp_path, monkeypatch)
    at.slider(key="wi_floor").set_value(0)
    at.slider(key="wi_w_correctness").set_value(1.0)
    at.slider(key="wi_w_cost").set_value(0.0)
    at.slider(key="wi_w_latency").set_value(0.0).run()
    assert not at.exception
    assert "Ship: " + GPT120 in " ".join(s.value for s in at.success)
    assert at.radio(key="wi_correctness").value == "accuracy"


def test_model_details_open_for_the_picked_model(tmp_path, monkeypatch):
    at = open_app(tmp_path, monkeypatch)
    at.selectbox(key="detail_model").set_value(QWEN).run()
    assert not at.exception
    text = shown(at)
    assert "Slowest cases" in text and "Most expensive cases" in text


def test_head_to_head_shows_agreement_and_disagreements(tmp_path, monkeypatch):
    at = open_app(tmp_path, monkeypatch)
    at.selectbox(key="h2h_a").set_value(GPT120)
    at.selectbox(key="h2h_b").set_value(QWEN).run()
    assert not at.exception
    h = explore.head_to_head(R.load_results(tmp_path / "results" / "full-run"), GPT120, QWEN)
    assert f"{h['agreement'] * 100:.1f}%" in shown(at)
    assert len(at.expander) >= min(5, len(h["disagreements"]))


def test_mistake_cell_filters_the_case_explorer(tmp_path, monkeypatch):
    at = open_app(tmp_path, monkeypatch)
    r = R.load_results(tmp_path / "results" / "full-run")
    top = max((c for c in explore.confusion(r) if not c["correct"]), key=lambda c: c["count"])
    at.session_state["cell_filter"] = {"label": top["label"], "answer": top["answer"], "model_id": None}
    at.run()
    assert not at.exception
    n = len(explore.cases_in_cell(r, top["label"], top["answer"]))
    assert f"Showing {n} of 74 cases" in shown(at)
    at.button(key="clear_cell_filter").click().run()
    assert "Showing 74 of 74 cases" in shown(at)


def test_case_explorer_has_label_and_disagree_filters(tmp_path, monkeypatch):
    at = open_app(tmp_path, monkeypatch)
    at.toggle(key="matrix_disagree").set_value(True).run()
    assert not at.exception
    label = at.selectbox(key="matrix_label").options[1]
    at.selectbox(key="matrix_label").set_value(label).run()
    assert not at.exception
    assert "Showing" in shown(at)


def test_download_buttons_for_summary_and_rows(tmp_path, monkeypatch):
    at = open_app(tmp_path, monkeypatch)
    keys = {getattr(b, "key", None) for b in at.get("download_button")}
    assert {"dl_summary.csv", "dl_rows.csv"} <= keys or len(at.get("download_button")) >= 2


def test_load_an_existing_run_from_the_run_tab(tmp_path, monkeypatch):
    at = open_app(tmp_path, monkeypatch)
    assert "full-run" in at.selectbox(key="load_run_pick").options
    at.button(key="load_run_go").click().run()
    assert not at.exception
    assert at.selectbox(key="source").value == "full-run"


def test_run_checks_access_first_and_drops_failing_models(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.number_input[0].set_value(2)
    at.text_input(key="typed").set_value("us.anthropic.claude-3-5-haiku-20241022-v1:0").run()
    at.button(key="run").click().run()
    assert not at.exception
    notes = " ".join(i.value for i in at.info) + " ".join(w.value for w in at.warning)
    assert "Dropped" in notes and "us.anthropic.claude-3-5-haiku-20241022-v1:0" in notes
    feed = at.session_state["run_feed"]
    assert feed["done"] == feed["total"] and feed["right"] + feed["wrong"] > 0
