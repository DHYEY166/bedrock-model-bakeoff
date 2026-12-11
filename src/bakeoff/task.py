"""A task is a CSV of cases plus a policy (or prompt) file.

The bundled example is card dispute triage (data/disputes). Any CSV works:
one row per case, an ID column, and optionally a label column with the
expected answer. The label is never sent to the model.
"""
import csv
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

DEFAULT_SYSTEM = (
    "You are a careful assistant. Follow the policy exactly. "
    "Reply with ONE JSON object and nothing else."
)


@dataclass
class Task:
    name: str
    cases: list
    policy: str
    labels: list
    id_column: str
    label_column: str | None = "label"
    answer_field: str = "decision"
    system: str = DEFAULT_SYSTEM
    case_title: str = "CASE"
    extra_fields: dict = field(default_factory=dict)
    hidden_columns: list = field(default_factory=list)   # columns the model must never see
    split_column: str | None = None                       # which split a case belongs to

    def case_id(self, case):
        return str(case[self.id_column])

    def label_of(self, case):
        if not self.label_column:
            return ""
        return str(case.get(self.label_column, "") or "").strip()

    def model_input(self, case):
        """The case as the model sees it: no label, no hidden columns, no split name."""
        skip = set(self.hidden_columns) | {self.label_column, self.split_column}
        return {k: v for k, v in case.items() if k not in skip}

    def split_of(self, case):
        if not self.split_column:
            return ""
        return str(case.get(self.split_column, "") or "")

    def splits(self):
        """Split names in the order they first appear. Empty when the task has no splits."""
        seen = []
        for c in self.cases:
            s = self.split_of(c)
            if s and s not in seen:
                seen.append(s)
        return seen

    def only_split(self, name):
        if name not in self.splits():
            raise ValueError(f"no split named '{name}'. Splits: {', '.join(self.splits()) or 'none'}")
        return replace(self, cases=[c for c in self.cases if self.split_of(c) == name])

    def has_labels(self):
        return any(self.label_of(c) for c in self.cases)


def select_cases(task, limit=None, per_split=None):
    """The cases to run: all, the first N, or the first N of every split."""
    if per_split:
        out = []
        for name in task.splits():
            out += [c for c in task.cases if task.split_of(c) == name][:per_split]
        return out
    return task.cases[:limit] if limit else list(task.cases)


def build_prompt(task, case):
    lines = [
        "POLICY:",
        task.policy.strip(),
        "",
        f"{task.case_title} (JSON):",
        json.dumps(task.model_input(case)),
        "",
        f"Pick exactly one {task.answer_field} from: {', '.join(task.labels)}.",
        "Return JSON with these keys:",
        f"  {task.answer_field} (one of the allowed values),",
    ]
    extras = list(task.extra_fields.items())
    for i, (key, desc) in enumerate(extras):
        end = "." if i == len(extras) - 1 else ","
        lines.append(f"  {key} ({desc}){end}")
    if not extras:
        lines[-1] = lines[-1].rstrip(",") + "."
    return "\n".join(lines)


def parse_reply(task, text):
    """Find the JSON object in a reply. Returns (dict, None) or (None, error).

    Tries every '{' in the text and keeps the last object that has an allowed
    answer, so a reply with prose or reasoning around the JSON still parses.
    """
    if not text or "{" not in text:
        return None, "no JSON in reply"
    decoder = json.JSONDecoder()
    found, last_err = None, "no JSON in reply"
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except json.JSONDecodeError as e:
            last_err = f"JSON error: {e}"[:120]
            continue
        if not isinstance(obj, dict) or task.answer_field not in obj:
            continue
        if str(obj.get(task.answer_field)) in task.labels:
            found = obj
        else:
            last_err = f"answer not allowed: {obj.get(task.answer_field)!r}"[:120]
    if found is None:
        return None, last_err
    return found, None


def _read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_task(config=None, data=None, policy=None, id_column=None, label_column=None,
              labels=None, answer_field=None, name=None, hidden_columns=None, split_column=None):
    """Load a task from a task.json file, from direct arguments, or both.

    Direct arguments win over the config file. Paths in a config file are
    relative to the config file.
    """
    cfg = {}
    base = Path(".")
    if config:
        config = Path(config)
        with open(config, encoding="utf-8") as f:
            cfg = json.load(f)
        base = config.parent
    data_path = Path(data) if data else (base / cfg["data"] if "data" in cfg else None)
    policy_path = Path(policy) if policy else (base / cfg["policy"] if "policy" in cfg else None)
    if data_path is None and not cfg.get("splits"):
        raise ValueError("no data CSV given (use --data or a task.json with a 'data' or 'splits' key)")
    if policy_path is None:
        raise ValueError("no policy or prompt file given (use --policy or a task.json with a 'policy' key)")

    split_col = split_column or cfg.get("split_column")
    if cfg.get("splits") and not data:
        split_col = split_col or "split"
        cases = []
        for split_name, rel in cfg["splits"].items():
            part = _read_csv(base / rel)
            if not part:
                raise ValueError(f"{base / rel} has no rows")
            for c in part:
                c[split_col] = split_name
            cases += part
        columns = []
        for c in cases:
            columns += [k for k in c if k not in columns]
        for c in cases:
            for k in columns:
                c.setdefault(k, "")
        data_path = base / next(iter(cfg["splits"].values()))
    else:
        cases = _read_csv(data_path)
        if not cases:
            raise ValueError(f"{data_path} has no rows")
        columns = list(cases[0].keys())
        if split_col and split_col not in columns:
            split_col = None

    label_col = label_column if label_column is not None else cfg.get("label_column", "label")
    if label_col and label_col not in columns:
        label_col = None  # no labels: accuracy is skipped, the judge can still score
    id_col = id_column or cfg.get("id_column")
    if not id_col:
        id_col = "id" if "id" in columns else None
    if id_col and id_col not in columns:
        raise ValueError(f"id column '{id_col}' not in {data_path}. Columns: {', '.join(columns)}")
    if not id_col:
        id_col = "_row"
        for i, c in enumerate(cases, 1):
            c["_row"] = str(i)
    ids = [str(c[id_col]) for c in cases]
    if len(ids) != len(set(ids)):
        dup = sorted({i for i in ids if ids.count(i) > 1})[:3]
        raise ValueError(f"duplicate case IDs in {id_col}: {', '.join(dup)}")

    if labels:
        allowed = [x.strip() for x in labels if x.strip()]
    elif cfg.get("labels"):
        allowed = list(cfg["labels"])
    elif label_col:
        allowed = sorted({str(c[label_col]).strip() for c in cases if str(c[label_col]).strip()})
    else:
        raise ValueError("no label column and no allowed answers. Pass --labels a,b,c")

    return Task(
        name=name or cfg.get("name") or data_path.stem,
        cases=cases,
        policy=Path(policy_path).read_text(encoding="utf-8"),
        labels=allowed,
        id_column=id_col,
        label_column=label_col,
        answer_field=answer_field or cfg.get("answer_field", "decision"),
        system=cfg.get("system", DEFAULT_SYSTEM),
        case_title=cfg.get("case_title", "CASE"),
        extra_fields=cfg.get("extra_fields", {}),
        hidden_columns=list(hidden_columns) if hidden_columns is not None else list(cfg.get("hidden_columns", [])),
        split_column=split_col,
    )
