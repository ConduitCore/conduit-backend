"""Golden questions generated from the actual Moodle data (no manual labelling)."""
import json
from pathlib import Path

UNANSWERABLE = [
    ("none-cafeteria", "What is on the cafeteria menu today?"),
    ("none-capital", "What is the capital of Australia?"),  # true in the world, but not in Moodle: must abstain
]


def _items(resp):
    if not isinstance(resp, dict):
        return []
    return [a for c in resp.get("courses", []) for a in c.get("assignments", [])]


def generate(raw, fmt_ts, max_questions=12, extra=None):
    """Answerable 'when is X due' questions + unanswerable questions + optional custom ones."""
    custom = list(extra or [])
    budget = max(max_questions - len(UNANSWERABLE) - len(custom), 0)
    out = []
    for c in raw["courses"]:
        for a in _items(raw["assignments"].get(c["id"])):
            if len(out) >= budget:
                break
            if not (a.get("name") and a.get("duedate")):
                continue
            due = fmt_ts(a["duedate"])
            out.append({"id": f"due-{c['id']}-{a.get('id', len(out))}", "kind": "answerable",
                        "question": f"When is {a['name']} due for {c.get('fullname')}?",
                        "evidence": [a["name"], due], "answer_contains": [due]})
    out += custom
    out += [{"id": i, "kind": "unanswerable", "question": q, "evidence": [], "answer_contains": []}
            for i, q in UNANSWERABLE]
    return out


def load_custom(path):
    """JSON list of {id, kind, question, evidence, answer_contains}."""
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    for g in items:
        g.setdefault("evidence", [])
        g.setdefault("answer_contains", [])
    return items
