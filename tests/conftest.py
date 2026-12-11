import pytest

from bakeoff.cli import main
from bakeoff.paths import EXAMPLE_TASK
from bakeoff.pricing import load_prices
from bakeoff.task import load_task


@pytest.fixture
def task():
    return load_task(config=EXAMPLE_TASK)


@pytest.fixture
def prices():
    return load_prices()["models"]


@pytest.fixture(scope="session")
def mock_results_dir(tmp_path_factory):
    """A small mock run over both splits, with the blind judge, written once per test session."""
    out = tmp_path_factory.mktemp("mock") / "run-a"
    main(["--mock", "--models", "us.amazon.ergo-1.0,openai.gpt-oss-120b-1:0,openai.gpt-oss-20b-1:0,"
          "us.anthropic.claude-3-5-haiku-20241022-v1:0", "--judge", "--per-split", "8", "--out-dir", str(out)])
    return out
