"""Copy the dispute policy and cases from the triage repo into the bundled task.

  python -m bakeoff.sync_data --triage ../bedrock-dispute-triage
  python -m bakeoff.sync_data --triage ../bedrock-dispute-triage --check

The policy is copied without its "Lookup tools (agent mode)" section, because the bake-off sends
the whole case in the prompt and gives the models no tools. --check changes nothing and exits 1
when a bundled file differs from the triage repo.
"""
import argparse
import sys
from pathlib import Path

from bakeoff.paths import DATA_DIR

TOOLS_HEADING = "## Lookup tools"
# (path inside the triage repo, file name in the bundled folder)
FILES = [("data/policy.md", "policy.md"), ("data/disputes.csv", "disputes.csv"),
         ("data/holdout/disputes_holdout.csv", "disputes_holdout.csv"),
         ("data/policy_rules.yaml", "policy_rules.yaml")]


# Files a triage folder may not have. The rules file is used only by --with-checker.
OPTIONAL = {"policy_rules.yaml"}


def policy_for_bakeoff(text):
    """The policy text without the agent-mode tools section."""
    if TOOLS_HEADING in text:
        text = text.split(TOOLS_HEADING)[0].rstrip() + "\n"
    return text


def wanted(triage, rel, name):
    raw = (triage / rel).read_text(encoding="utf-8")
    return policy_for_bakeoff(raw) if name == "policy.md" else raw


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bakeoff.sync_data", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--triage", required=True, help="path to a clone of bedrock-dispute-triage")
    ap.add_argument("--dest", default=str(DATA_DIR / "disputes"), help="bundled folder to write")
    ap.add_argument("--check", action="store_true", help="only compare, change nothing")
    args = ap.parse_args(argv)
    triage, dest = Path(args.triage), Path(args.dest)
    if not triage.is_dir():
        print(f"error: triage folder not found: {triage}")
        return 2
    differ = []
    for rel, name in FILES:
        if not (triage / rel).exists():
            if name in OPTIONAL:
                print(f"skipped: {name} (not in this triage folder)")
                continue
            print(f"error: {triage / rel} not found")
            return 2
        want = wanted(triage, rel, name)
        target = dest / name
        same = target.exists() and target.read_text(encoding="utf-8") == want
        if args.check:
            print(f"{'same' if same else 'DIFFERENT'}: {name}")
            if not same:
                differ.append(name)
        else:
            dest.mkdir(parents=True, exist_ok=True)
            target.write_text(want, encoding="utf-8")
            print(f"{'unchanged' if same else 'wrote'}: {name}")
    if differ:
        print("Out of date: " + ", ".join(differ) + ". Run without --check to update.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
