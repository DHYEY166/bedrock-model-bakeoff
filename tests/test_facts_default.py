"""facts becomes the default checker retry mode; wording and caption fixes."""
import json
from pathlib import Path

import pytest

from bakeoff import report, runner
from bakeoff.cli import main, parse_args

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
COPY_SENTENCE = "so a model can pass the retry by copying that decision"


def test_new_default_retry_mode_is_facts():
    assert parse_args([]).retry_mode == "facts"
    assert runner.RunConfig().retry_mode == "facts"


def test_cli_checker_run_without_the_flag_uses_facts(tmp_path):
    out = tmp_path / "wc"
    main(["--mock", "--with-checker", "--models", "us.amazon.ergo-1.0", "--per-split", "3", "--out-dir", str(out)])
    assert json.loads((out / "run.json").read_text())["retry_mode"] == "facts"
    md = (out / "summary.md").read_text()
    assert "Retry mode: facts" in md
    assert COPY_SENTENCE not in md
    # Updated: facts mode now says this once, in the Retry mode paragraph.
    assert "not told the answer" in md


def test_answer_mode_keeps_the_copying_sentence(tmp_path):
    out = tmp_path / "ans"
    main(["--mock", "--with-checker", "--retry-mode", "answer", "--models", "us.amazon.ergo-1.0", "--per-split", "3",
          "--out-dir", str(out)])
    assert json.loads((out / "run.json").read_text())["retry_mode"] == "answer"
    assert COPY_SENTENCE in (out / "summary.md").read_text()


def test_old_checker_run_without_a_mode_is_labeled_answer(tmp_path):
    out = tmp_path / "old"
    main(["--mock", "--with-checker", "--retry-mode", "answer", "--models", "us.amazon.ergo-1.0", "--per-split", "3",
          "--out-dir", str(out)])
    run = json.loads((out / "run.json").read_text())
    run.pop("retry_mode")
    (out / "run.json").write_text(json.dumps(run))
    assert main(["--rescore", str(out)]) == 0
    md = (out / "summary.md").read_text()
    assert "Retry mode: answer" in md and COPY_SENTENCE in md


def test_plain_run_without_checker_still_works():
    assert main(["--mock", "--models", "us.amazon.ergo-1.0", "--limit", "2", "--out-dir", "/tmp/plain-default-check"]) == 0


def test_scatter_caption_in_checker_mode_talks_about_the_pick_rule():
    src = APP.read_text()
    assert "The red band marks models that do not pass the checker pick rule" in src


def test_app_run_tab_defaults_to_facts(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(str(APP), default_timeout=90).run()
    at.toggle(key="with_checker").set_value(True).run()
    assert not at.exception
    assert at.radio(key="retry_mode").value == "facts"
