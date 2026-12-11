"""The app formats the checker comparison percentages with one decimal."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from bakeoff.cli import main  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_agrees_column_is_formatted_as_a_percent(tmp_path, monkeypatch):
    main(["--mock", "--with-checker", "--models", "us.amazon.ergo-1.0,qwen.qwen3-32b-v1:0", "--per-split", "5",
          "--out-dir", str(tmp_path / "results" / "wc")])
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=90).run()
    assert not at.exception
    src = Path(APP).read_text()
    assert '"Agrees with rules first try (%)": st.column_config.NumberColumn("Agrees with rules first try", format="%.1f%%")' in src
