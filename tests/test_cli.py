import csv
import json

from bakeoff.cli import main


def test_mock_end_to_end(tmp_path, capsys):
    out = tmp_path / "out"
    models = ",".join(["us.amazon.ergo-1.0", "openai.gpt-oss-120b-1:0", "cohere.command-r-plus-v1:0",
                       "us.anthropic.claude-3-5-haiku-20241022-v1:0"])
    assert main(["--mock", "--models", models, "--judge", "--limit", "8", "--out-dir", str(out)]) == 0
    text = capsys.readouterr().out
    assert "MOCK RUN" in text and "skipped us.anthropic" in text
    md = (out / "summary.md").read_text()
    assert md.startswith("> MOCK RUN")
    assert "n/a (add to prices.json)" in md  # cohere has no price
    assert "0.75 correctness, 0.25 latency" in md
    rows = list(csv.DictReader(open(out / "rows.csv")))
    assert len(rows) == 24 and {r["mock"] for r in rows} == {"1"}
    run = json.loads((out / "run.json").read_text())
    assert run["mock"] is True and "us.anthropic.claude-3-5-haiku-20241022-v1:0" in run["skipped"]
    assert (out / "judge.csv").exists()


def test_score_only_rebuilds_summary(tmp_path, capsys):
    out = tmp_path / "o"
    main(["--mock", "--models", "us.amazon.ergo-1.0,openai.gpt-oss-120b-1:0", "--limit", "4", "--out-dir", str(out)])
    (out / "summary.md").unlink()
    assert main(["--score-only", "--out-dir", str(out), "--weights", "1,0,0"]) == 0
    assert "1.00 correctness" in (out / "summary.md").read_text()


def test_list_models_mock(capsys):
    assert main(["--mock", "--list-models"]) == 0
    out = capsys.readouterr().out
    for company in ["Amazon", "Anthropic", "Meta", "Mistral AI", "OpenAI"]:
        assert company in out


def test_check_access_skips_denied(tmp_path, capsys):
    out = tmp_path / "o"
    main(["--mock", "--check-access", "--models", "us.anthropic.claude-3-5-haiku-20241022-v1:0,openai.gpt-oss-120b-1:0",
          "--limit", "2", "--out-dir", str(out)])
    assert "AccessDenied" in capsys.readouterr().out
    rows = list(csv.DictReader(open(out / "rows.csv")))
    assert {r["model_id"] for r in rows} == {"openai.gpt-oss-120b-1:0"}


def test_many_models_need_yes_when_live(monkeypatch, capsys):
    import sys
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    ids = ",".join(f"x.model-{i}" for i in range(9))
    assert main(["--models", ids]) == 1
    assert "--yes" in capsys.readouterr().out
