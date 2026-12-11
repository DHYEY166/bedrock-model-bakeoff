"""DEMO_MOCK_ONLY=1 locks the tool to mock mode, so a hosted demo can never call Bedrock."""
from pathlib import Path
from unittest import mock

import pytest

from bakeoff import clients
from bakeoff.cli import main

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")


@pytest.fixture
def locked(monkeypatch):
    monkeypatch.setenv("DEMO_MOCK_ONLY", "1")


def test_live_clients_are_refused_and_boto3_is_never_called(locked):
    with mock.patch("boto3.client", side_effect=AssertionError("boto3 must not be called")):
        with pytest.raises(clients.LiveModeLocked) as info:
            clients.runtime_client("us-east-1")
        with pytest.raises(clients.LiveModeLocked):
            clients.control_client("us-east-1")
    assert "DEMO_MOCK_ONLY" in str(info.value)


def test_mock_clients_still_work_when_locked(locked):
    assert clients.control_client("us-east-1", mock=True) is not None
    assert clients.runtime_client("us-east-1", mock=True) is not None


@pytest.mark.parametrize("value", ["", "0", "false", "no"])
def test_other_values_do_not_lock(monkeypatch, value):
    monkeypatch.setenv("DEMO_MOCK_ONLY", value)
    with mock.patch("boto3.client", return_value=object()) as m:
        clients.control_client("us-east-1")
    assert m.called


def test_cli_live_run_exits_2_with_a_clear_message(locked, capsys):
    with mock.patch("boto3.client", side_effect=AssertionError("boto3 must not be called")):
        code = main(["--list-models"])
    err = capsys.readouterr().err
    assert code == 2
    assert "DEMO_MOCK_ONLY" in err and "Traceback" not in err


def test_cli_mock_run_still_works_when_locked(locked, capsys):
    assert main(["--mock", "--list-models"]) == 0


def test_app_mock_toggle_is_on_and_cannot_be_changed(locked, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    toggle = at.toggle(key="mock")
    assert toggle.value is True
    assert toggle.disabled is True
    assert "DEMO_MOCK_ONLY" in " ".join(m.value for m in list(at.info) + list(at.caption))


def test_app_mock_toggle_is_free_when_not_locked(monkeypatch, tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("DEMO_MOCK_ONLY", raising=False)
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert at.toggle(key="mock").disabled is False
