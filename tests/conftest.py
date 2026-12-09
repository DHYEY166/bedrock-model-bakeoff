import pytest

from bakeoff.paths import EXAMPLE_TASK
from bakeoff.pricing import load_prices
from bakeoff.task import load_task


@pytest.fixture
def task():
    return load_task(config=EXAMPLE_TASK)


@pytest.fixture
def prices():
    return load_prices()["models"]
