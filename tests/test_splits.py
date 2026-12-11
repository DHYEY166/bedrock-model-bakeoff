import csv
import json

import pytest

from bakeoff.paths import EXAMPLE_TASK, FULL_TASK
from bakeoff.task import build_prompt, load_task, select_cases

RULE_ORDER = ["P3", "P9", "P8", "P1", "P5", "P4", "P6", "P2", "P7"]


@pytest.fixture(scope="module")
def full():
    return load_task(config=FULL_TASK)


def test_original_task_is_unchanged():
    t = load_task(config=EXAMPLE_TASK)
    assert len(t.cases) == 40 and t.splits() == []


def test_full_task_has_both_splits(full):
    assert len(full.cases) == 74
    assert full.splits() == ["original", "holdout"]
    counts = {s: sum(1 for c in full.cases if full.split_of(c) == s) for s in full.splits()}
    assert counts == {"original": 40, "holdout": 34}
    assert full.labels == ["auto_credit", "request_info", "escalate_fraud", "deny_with_reason", "human_review"]
    assert all(full.label_of(c) in full.labels for c in full.cases)


def test_case_ids_are_unique(full):
    ids = [full.case_id(c) for c in full.cases]
    assert len(ids) == len(set(ids))
    assert ids[0] == "D-1001" and "H-2001" in ids


def test_hidden_columns_never_reach_the_prompt(full):
    for c in full.cases:
        shown = full.model_input(c)
        for hidden in ("label", "label_rationale", "kind", "split"):
            assert hidden not in shown
        prompt = build_prompt(full, c)
        assert '"label' not in prompt and '"kind"' not in prompt and '"split"' not in prompt
        rationale = c.get("label_rationale")
        if rationale:
            assert rationale not in prompt


def test_holdout_prompt_still_has_the_case_facts(full):
    case = next(c for c in full.cases if full.case_id(c) == "H-2001")
    prompt = build_prompt(full, case)
    assert "99.99" in prompt and "Brightwave Electronics" in prompt


def test_hidden_columns_and_split_column_from_a_custom_task(tmp_path):
    (tmp_path / "a.csv").write_text("id,text,expected,note\n1,hi,yes,secret one\n2,yo,no,secret two\n")
    (tmp_path / "b.csv").write_text("id,text,expected,note\n3,hey,yes,secret three\n")
    (tmp_path / "p.md").write_text("Say yes or no.")
    (tmp_path / "task.json").write_text(json.dumps({
        "data": "a.csv", "policy": "p.md", "label_column": "expected", "hidden_columns": ["note"],
        "splits": {"first": "a.csv", "second": "b.csv"}}))
    t = load_task(config=tmp_path / "task.json")
    assert t.splits() == ["first", "second"] and len(t.cases) == 3
    assert "note" not in t.model_input(t.cases[0]) and "expected" not in t.model_input(t.cases[0])
    assert "secret" not in build_prompt(t, t.cases[2])
    assert t.split_of(t.cases[2]) == "second"


def test_duplicate_ids_across_splits_are_an_error(tmp_path):
    (tmp_path / "a.csv").write_text("id,text,expected\n1,hi,yes\n")
    (tmp_path / "b.csv").write_text("id,text,expected\n1,hey,no\n")
    (tmp_path / "p.md").write_text("x")
    (tmp_path / "task.json").write_text(json.dumps({
        "policy": "p.md", "label_column": "expected", "splits": {"a": "a.csv", "b": "b.csv"}}))
    with pytest.raises(ValueError, match="duplicate"):
        load_task(config=tmp_path / "task.json")


def test_select_cases_limit_and_per_split(full):
    assert len(select_cases(full)) == 74
    assert len(select_cases(full, limit=5)) == 5
    both = select_cases(full, per_split=3)
    assert len(both) == 6
    assert [full.split_of(c) for c in both] == ["original"] * 3 + ["holdout"] * 3


def test_only_split(full):
    h = full.only_split("holdout")
    assert len(h.cases) == 34 and h.splits() == ["holdout"]
    with pytest.raises(ValueError):
        full.only_split("nope")


def test_policy_has_all_rules_in_the_stated_order(full):
    p = full.policy
    for i in range(1, 10):
        assert f"- P{i} " in p
    order_text = p.split("## Rule order")[1]
    found = [r for r in __import__("re").findall(r"P\d", order_text.split("Edge cases")[0])]
    assert found == RULE_ORDER
    assert "Lookup tools" not in p and "get_transaction" not in p


def test_bundled_holdout_csv_has_the_hidden_columns():
    from bakeoff.paths import DATA_DIR
    with open(DATA_DIR / "disputes" / "disputes_holdout.csv", encoding="utf-8", newline="") as f:
        header = next(csv.reader(f))
    assert "label_rationale" in header and "kind" in header and header.count("label") == 1
