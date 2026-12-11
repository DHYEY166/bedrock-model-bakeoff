"""The results loader and the Streamlit app show the accuracy floor."""
import json
import shutil
from pathlib import Path

import pytest

from bakeoff import results as R

FIXTURE = Path(__file__).parent / "fixtures" / "full_run_74"
QWEN = "qwen.qwen3-32b-v1:0"
GPT120 = "openai.gpt-oss-120b-1:0"
ERGO = "us.amazon.ergo-1.0"
FLOOR_ORDER = [GPT120, ERGO, QWEN, "openai.gpt-oss-20b-1:0", "mistral.mistral-large-3-675b-instruct",
               "us.amazon.nova-2-lite-v1:0", "deepseek.v3.2"]


def fixture_copy(tmp_path):
    dst = tmp_path / "full-run"
    shutil.copytree(FIXTURE, dst)
    return dst


def set_floor(d, value):
    run = json.loads((d / "run.json").read_text())
    run["min_accuracy"] = value
    (d / "run.json").write_text(json.dumps(run))


def test_loader_applies_the_default_floor_to_an_old_run(tmp_path):
    r = R.load_results(fixture_copy(tmp_path))
    assert r.min_accuracy == 0.90
    assert [s["model_id"] for s in r.summary] == FLOOR_ORDER


def test_loader_uses_the_floor_saved_in_run_json(tmp_path):
    d = fixture_copy(tmp_path)
    set_floor(d, 0.0)
    r = R.load_results(d)
    assert r.min_accuracy == 0.0
    assert r.summary[0]["model_id"] == QWEN


def test_leaderboard_marks_models_below_the_floor(tmp_path):
    board = R.leaderboard(R.load_results(fixture_copy(tmp_path)))
    assert [b["model_id"] for b in board] == FLOOR_ORDER
    by = {b["model_id"]: b for b in board}
    assert by[GPT120]["is_winner"] and by[GPT120]["below_floor"] is False
    assert by[ERGO]["below_floor"] is False and not by[ERGO]["is_winner"]
    assert by[QWEN]["below_floor"] is True and not by[QWEN]["is_winner"]
    assert by[GPT120]["rank"] == 1 and by[ERGO]["rank"] == 2


def test_kpis_recommend_the_model_above_the_floor(tmp_path):
    k = R.kpis(R.load_results(fixture_copy(tmp_path)))
    assert k["winner"]["model_id"] == GPT120
    assert k["min_accuracy"] == 0.90


def test_verdict_in_the_app_follows_the_floor(tmp_path):
    text = R.verdict_text(R.load_results(fixture_copy(tmp_path)))
    assert text.startswith("Ship: openai.gpt-oss-120b-1:0")


def test_no_model_above_the_floor_means_no_recommendation(tmp_path):
    d = fixture_copy(tmp_path)
    set_floor(d, 0.97)
    r = R.load_results(d)
    assert not any(b["is_winner"] for b in R.leaderboard(r))
    k = R.kpis(r)
    assert k is None or k["winner"] is None
    assert "Ship:" not in R.verdict_text(r)


def open_app(tmp_path, monkeypatch, d):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    # The app lists the folders under results/. The box to open another folder is only
    # shown once at least one results folder exists, so put the run there.
    listed = tmp_path / "results" / d.name
    if not listed.exists():
        shutil.copytree(d, listed)
    monkeypatch.chdir(tmp_path)
    app = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
    at = AppTest.from_file(app, default_timeout=60).run()
    assert not at.exception
    assert d.name in at.selectbox(key="source").options
    return at


def test_app_shows_the_floor_and_recommends_gpt_oss_120b(tmp_path, monkeypatch):
    at = open_app(tmp_path, monkeypatch, fixture_copy(tmp_path))
    text = "\n".join(m.value for m in at.markdown)
    assert "floor" in text.lower() and "90%" in text
    assert "below 90% floor" in text
    success = " ".join(s.value for s in at.success)
    assert "Ship: openai.gpt-oss-120b-1:0" in success
    rec = [m.value for m in at.markdown if "Recommended model" in m.value]
    assert rec and "gpt-oss-120b" in rec[0]


def test_app_recommends_nothing_when_no_model_passes(tmp_path, monkeypatch):
    d = fixture_copy(tmp_path)
    set_floor(d, 0.97)
    at = open_app(tmp_path, monkeypatch, d)
    shown = "\n".join(m.value for m in at.markdown) + " ".join(s.value for s in at.success) \
        + " ".join(w.value for w in at.warning) + " ".join(i.value for i in at.info)
    assert "Ship:" not in shown
    assert "No model meets the 97% accuracy bar" in shown
