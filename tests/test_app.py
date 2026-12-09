from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_runs_in_mock_mode():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("MOCK RUN" in w.value for w in at.warning)
    at.number_input[0].set_value(5).run()
    at.button(key="run").click().run()
    assert not at.exception
    assert any("Ship:" in s.value for s in at.success)
    assert len(at.dataframe) >= 1
