import pytest

from bakeoff.task import build_prompt, load_task, parse_reply


def test_bundled_task(task):
    assert len(task.cases) == 40
    assert task.id_column == "dispute_id"
    assert len(task.labels) == 5
    p = build_prompt(task, task.cases[0])
    assert p.startswith("POLICY:") and "DISPUTE CASE (JSON):" in p
    assert '"label"' not in p
    assert "Pick exactly one decision from: auto_credit" in p
    assert p.rstrip().endswith("missing_info (list of strings, empty if nothing is missing).")


def test_parse_reply_variants(task):
    good, err = parse_reply(task, 'Thinking... {"x": 1} final: {"decision": "auto_credit", "reason": "ok"}')
    assert good["decision"] == "auto_credit" and err is None
    assert parse_reply(task, "")[0] is None
    bad, err = parse_reply(task, '{"decision": "approve"}')
    assert bad is None and "not allowed" in err
    fenced, _ = parse_reply(task, 'json\n{"decision": "human_review"}\n')
    assert fenced["decision"] == "human_review"


def test_custom_csv_without_labels(tmp_path):
    (tmp_path / "c.csv").write_text("text\nhello\nworld\n")
    (tmp_path / "p.md").write_text("Classify the greeting.")
    t = load_task(data=tmp_path / "c.csv", policy=tmp_path / "p.md", labels=["greet", "other"],
                  answer_field="category")
    assert t.id_column == "_row" and t.case_id(t.cases[1]) == "2"
    assert t.label_column is None and not t.has_labels()
    assert "Pick exactly one category from: greet, other." in build_prompt(t, t.cases[0])


def test_custom_csv_labels_from_column(tmp_path):
    (tmp_path / "c.csv").write_text("id,body,expected\n1,a,yes\n2,b,no\n3,c,yes\n")
    (tmp_path / "p.md").write_text("Answer yes or no.")
    t = load_task(data=tmp_path / "c.csv", policy=tmp_path / "p.md", label_column="expected")
    assert t.labels == ["no", "yes"] and t.label_of(t.cases[0]) == "yes"
    assert "expected" not in t.model_input(t.cases[0])


def test_missing_labels_and_answers_is_an_error(tmp_path):
    (tmp_path / "c.csv").write_text("text\nhello\n")
    (tmp_path / "p.md").write_text("x")
    with pytest.raises(ValueError):
        load_task(data=tmp_path / "c.csv", policy=tmp_path / "p.md")
