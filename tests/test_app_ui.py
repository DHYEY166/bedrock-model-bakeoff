import re
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")


def md_text(at):
    return "\n".join(m.value for m in at.markdown)


def test_empty_state_is_friendly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "No results yet" in md_text(at)
    assert at.button(key="load_sample") is not None
    assert not any("Recommended model" in m.value for m in at.markdown)


def test_sample_button_shows_the_dashboard(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.button(key="load_sample").click().run()
    assert not at.exception
    text = md_text(at)
    assert "Recommended model" in text and "MOCK" in " ".join(w.value for w in at.warning)
    assert len(at.get("vega_lite_chart")) + len(at.get("arrow_vega_lite_chart")) >= 3   # name differs by version
    assert len(at.dataframe) >= 3          # leaderboard, split table, case matrix


def test_it_opens_a_results_folder(tmp_path, monkeypatch, mock_results_dir):
    import shutil
    shutil.copytree(mock_results_dir, tmp_path / "results" / "run-a")
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "No results yet" not in md_text(at)
    assert "Recommended model" in md_text(at)
    assert "run-a" in at.selectbox(key="source").options


def test_case_drill_down_shows_expected_and_each_model(tmp_path, monkeypatch, mock_results_dir):
    import shutil
    shutil.copytree(mock_results_dir, tmp_path / "results" / "run-a")
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=60).run()
    pick = at.selectbox(key="case_pick")
    pick.set_value(pick.options[3]).run()
    assert not at.exception
    assert "Expected answer" in md_text(at)


def test_split_filter_changes_the_case_matrix(tmp_path, monkeypatch, mock_results_dir):
    import shutil
    shutil.copytree(mock_results_dir, tmp_path / "results" / "run-a")
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio(key="matrix_split").set_value("holdout").run()
    assert not at.exception
    at.toggle(key="matrix_misses").set_value(True).run()
    assert not at.exception


def test_no_emoji_or_em_dash_in_the_ui_files():
    files = [ROOT / "app" / "streamlit_app.py", ROOT / "docs" / "design.md", ROOT / "README.md",
             ROOT / ".streamlit" / "config.toml", *sorted((ROOT / "src" / "bakeoff" / "ui").glob("*.py"))]
    assert len(files) >= 6
    bad = re.compile("[\u2014\u2600-\u27bf\U0001f000-\U0001faff\ufe0f]")
    for f in files:
        assert not bad.search(f.read_text(encoding="utf-8")), f
