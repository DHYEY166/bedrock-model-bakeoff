"""The app shows a --with-checker run: model alone vs with checker, and the run toggle."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from bakeoff import explore  # noqa: E402
from bakeoff import results as R  # noqa: E402
from bakeoff.cli import main  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture(scope="module")
def checker_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("wc")
    out = root / "results" / "with-checker"
    main(["--mock", "--with-checker", "--models", "us.amazon.ergo-1.0,openai.gpt-oss-120b-1:0,qwen.qwen3-32b-v1:0",
          "--per-split", "5", "--out-dir", str(out)])
    return root, out


def test_loader_keeps_the_checker_pick_rule(checker_run):
    _, out = checker_run
    r = R.load_results(out)
    assert r.run["with_checker"] is True
    for s in r.summary:
        assert isinstance(s["meets_accuracy_floor"], bool)
        assert s["unsafe_errors"] is not None and s["alone_accuracy"] is not None
    assert R.verdict_text(r).replace("MOCK: ", "").startswith(("Ship with the checker", "With the checker"))


def test_comparison_rows(checker_run):
    _, out = checker_run
    rows = explore.checker_comparison(R.load_results(out))
    assert len(rows) == 3
    for x in rows:
        for k in ("model_id", "alone_accuracy", "accuracy", "unsafe_errors", "extra_human_reviews",
                  "automation_rate", "checker_retries", "cost_increase_pct"):
            assert k in x


def test_what_if_on_a_checker_run_keeps_the_checker_rule(checker_run):
    _, out = checker_run
    r = R.load_results(out)
    view = explore.what_if(r, {"correctness": 1, "cost": 0, "latency": 0}, 0.9, "accuracy")
    assert all("unsafe_errors" in s for s in view.summary)


def test_app_shows_model_alone_vs_with_checker(checker_run, monkeypatch):
    root, _ = checker_run
    monkeypatch.chdir(root)
    at = AppTest.from_file(APP, default_timeout=90).run()
    assert not at.exception
    text = "\n".join(m.value for m in at.markdown)
    assert "Model alone vs with checker" in text
    assert "Unsafe errors" in text or any("Unsafe" in str(d.value) for d in at.dataframe)


def test_run_tab_has_a_with_checker_toggle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=90).run()
    at.toggle(key="with_checker").set_value(True).run()
    assert not at.exception
    assert any("checker" in m.value.lower() for m in at.markdown if "Estimated cost" in m.value or "Calls" in m.value)
