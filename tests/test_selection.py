import pytest

from bakeoff import catalog
from bakeoff.cli import pick_interactively


@pytest.fixture
def entries():
    rows = [("Amazon", "us.amazon.ergo-1.0"), ("Amazon", "us.amazon.nova-2-lite-v1:0"),
            ("Meta", "us.meta.llama4-maverick-17b-instruct-v1:0"), ("Mistral AI", "mistral.mistral-large-3-675b-instruct"),
            ("OpenAI", "openai.gpt-oss-120b-1:0")]
    return [{"n": i, "company": c, "id": m, "name": m, "how": "x", "price_known": True}
            for i, (c, m) in enumerate(rows, 1)]


def test_numbers_and_ranges(entries):
    ids, problems = catalog.parse_selection("1, 3-4", entries)
    assert ids == ["us.amazon.ergo-1.0", "us.meta.llama4-maverick-17b-instruct-v1:0",
                   "mistral.mistral-large-3-675b-instruct"]
    assert problems == []


def test_reversed_range_and_duplicates(entries):
    ids, _ = catalog.parse_selection("2-1,1", entries)
    assert ids == ["us.amazon.ergo-1.0", "us.amazon.nova-2-lite-v1:0"]


def test_whole_company_case_insensitive_and_partial(entries):
    assert catalog.parse_selection("amazon", entries)[0] == ["us.amazon.ergo-1.0", "us.amazon.nova-2-lite-v1:0"]
    assert catalog.parse_selection("mistral", entries)[0] == ["mistral.mistral-large-3-675b-instruct"]


def test_explicit_ids_and_all(entries):
    assert catalog.parse_selection("openai.gpt-oss-120b-1:0", entries)[0] == ["openai.gpt-oss-120b-1:0"]
    assert len(catalog.parse_selection("all", entries)[0]) == 5


def test_problems_are_reported(entries):
    ids, problems = catalog.parse_selection("9, 4-7, nope", entries)
    assert ids == ["mistral.mistral-large-3-675b-instruct", "openai.gpt-oss-120b-1:0"]
    assert len(problems) == 3


def test_ambiguous_company():
    entries = [{"n": 1, "company": "Meta", "id": "a", "name": "a", "how": "", "price_known": False},
               {"n": 2, "company": "Metaverse Labs", "id": "b", "name": "b", "how": "", "price_known": False}]
    ids, problems = catalog.parse_selection("met", entries)
    assert ids == [] and "more than one company" in problems[0]
    assert catalog.parse_selection("meta", entries)[0] == ["a"]  # exact match wins


def test_interactive_pick_retries_until_valid(entries, capsys):
    answers = iter(["99", "Meta,5"])
    chosen = pick_interactively(entries, input_fn=lambda _: next(answers))
    assert chosen == ["us.meta.llama4-maverick-17b-instruct-v1:0", "openai.gpt-oss-120b-1:0"]
    assert "no model number 99" in capsys.readouterr().out
