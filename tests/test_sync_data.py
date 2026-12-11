from bakeoff.paths import DATA_DIR
from bakeoff.sync_data import main as sync_main

TOOLS = "\n## Lookup tools (agent mode)\n\nBy default the agent gets ids only.\n"


def make_triage(tmp_path, policy_extra=""):
    t = tmp_path / "triage"
    (t / "data" / "holdout").mkdir(parents=True)
    (t / "data" / "policy.md").write_text("# Policy\n\n- P1 Window.\n" + policy_extra + TOOLS)
    (t / "data" / "disputes.csv").write_text("dispute_id,label\nD-1,auto_credit\n")
    (t / "data" / "holdout" / "disputes_holdout.csv").write_text("dispute_id,label,label_rationale,kind\nH-1,auto_credit,r,plain\n")
    return t


def test_sync_copies_files_and_drops_the_tools_section(tmp_path):
    t = make_triage(tmp_path)
    dest = tmp_path / "dest"
    assert sync_main(["--triage", str(t), "--dest", str(dest)]) == 0
    assert "Lookup tools" not in (dest / "policy.md").read_text()
    assert (dest / "policy.md").read_text().startswith("# Policy")
    assert (dest / "disputes.csv").read_text().startswith("dispute_id,label")
    assert (dest / "disputes_holdout.csv").exists()


def test_check_mode_passes_when_in_sync_and_fails_otherwise(tmp_path, capsys):
    t = make_triage(tmp_path)
    dest = tmp_path / "dest"
    sync_main(["--triage", str(t), "--dest", str(dest)])
    assert sync_main(["--triage", str(t), "--dest", str(dest), "--check"]) == 0
    (t / "data" / "policy.md").write_text("# Policy\n\n- P1 Window changed.\n" + TOOLS)
    assert sync_main(["--triage", str(t), "--dest", str(dest), "--check"]) == 1
    assert "policy.md" in capsys.readouterr().out


def test_missing_triage_folder_is_a_clear_error(tmp_path, capsys):
    assert sync_main(["--triage", str(tmp_path / "nope"), "--dest", str(tmp_path / "d")]) == 2
    assert "not found" in capsys.readouterr().out


def test_bundled_files_exist():
    for name in ("policy.md", "disputes.csv", "disputes_holdout.csv", "task.json", "task_full.json"):
        assert (DATA_DIR / "disputes" / name).exists()
