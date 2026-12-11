"""Summary wording: facts mode says once that the answer was left out, and a checker rescore names the pick rule."""

from bakeoff.cli import main

COPY_SENTENCE = "so a model can pass the retry by copying that decision"
LEFT_OUT = "The model was not told the answer: the rules' decision and the deciding rule were left out."


def make_run(tmp_path, name, extra):
    out = tmp_path / name
    assert main(["--mock", "--models", "us.amazon.ergo-1.0", "--per-split", "3", "--out-dir", str(out)] + extra) == 0
    return out


def test_facts_mode_says_the_answer_was_left_out_once(tmp_path):
    out = make_run(tmp_path, "facts", ["--with-checker", "--retry-mode", "facts"])
    md = (out / "summary.md").read_text()
    assert LEFT_OUT in md
    assert "The retry did not include the answer." not in md
    assert md.count("not told the answer") == 1
    assert COPY_SENTENCE not in md
    assert main(["--rescore", str(out)]) == 0
    md = (out / "summary.md").read_text()
    assert LEFT_OUT in md
    assert "The retry did not include the answer." not in md


def test_answer_mode_keeps_the_copying_sentence(tmp_path):
    out = make_run(tmp_path, "answer", ["--with-checker", "--retry-mode", "answer"])
    md = (out / "summary.md").read_text()
    assert "Retry mode: answer. The retry message told the model the rules' decision and the deciding rule." in md
    assert COPY_SENTENCE in md


def test_checker_rescore_final_line_names_the_pick_rule(tmp_path, capsys):
    out = make_run(tmp_path, "wc", ["--with-checker"])
    capsys.readouterr()
    assert main(["--rescore", str(out)]) == 0
    printed = capsys.readouterr().out
    last = [line for line in printed.splitlines() if line.startswith("Rescored ")]
    assert last == [f"Rescored {out} with the checker pick rule. Written to {out}/. No model was called."]
    assert "accuracy floor" not in printed.lower()


def test_plain_rescore_final_line_keeps_the_accuracy_floor(tmp_path, capsys):
    out = make_run(tmp_path, "plain", [])
    capsys.readouterr()
    assert main(["--rescore", str(out)]) == 0
    printed = capsys.readouterr().out
    assert f"Rescored {out} with an accuracy floor of 90%. Written to {out}/. No model was called." in printed
