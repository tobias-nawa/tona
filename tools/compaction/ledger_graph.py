"""Format of the decision ledger and its scope graph (Lookback, #111), a validator, and a builder for test data.

The replay tool, the behaviour benchmark and the later app view (#113) exchange one JSON document,
`lookback-ledger-graph/1`:

    {
      "format": "lookback-ledger-graph/1",
      "nodes":   [{"id": "n1", "kind": "product|module|part", "name": str, "parent": "n0" | null,
                   "origin": "folder|summary", "turn": int | null}],
      "entries": [{"id": "e1", "node": "n2", "subject": str, "value": str, "turn": int,
                   "status": "new|duplicate|superseded|moved|conflict",
                   "superseded_by": "e2" | null, "conflicts_with": ["e3"], "source_text": str,
                   "history": [{"turn": int, "event": "created|duplicate_of|superseded_by|moved|conflict_with",
                                "entry": "e2" | null, "node": "n3" | null, "note": str}]}],
      "edges":   [{"from": id, "to": id, "kind": "contains|superseded_by|moved_to|conflict"}]
    }

Products have no parent; a module has a product (or module) as parent; a part has a module as parent. An entry sits on
the most specific node. `source_text` is the text of the source turn, clipped to 600 characters. A document holds
session content: it stays under work/ and never goes into the repository; `ledger_view.html` shows it offline.
"""

import json

FORMAT = "lookback-ledger-graph/1"
NODE_KINDS = {"product", "module", "part"}
STATUSES = {"new", "duplicate", "superseded", "moved", "conflict"}
EVENTS = {"created", "duplicate_of", "superseded_by", "moved", "conflict_with"}
EDGE_KINDS = {"contains", "superseded_by", "moved_to", "conflict"}


def validate(doc):
    """Problems of a document as a list of strings (empty: valid)."""
    if doc.get("format") != FORMAT:
        return [f"format is not {FORMAT}"]
    nodes = {n["id"]: n for n in doc.get("nodes", [])}
    entries = {e["id"]: e for e in doc.get("entries", [])}
    errors = []
    for n in nodes.values():
        if n["kind"] not in NODE_KINDS:
            errors.append(f"node {n['id']}: kind {n['kind']}")
        if n.get("parent") is not None and n["parent"] not in nodes:
            errors.append(f"node {n['id']}: unknown parent {n['parent']}")
    for e in entries.values():
        errors += _entry_errors(e, nodes, entries)
    ids = {*nodes, *entries}
    errors += [f"edge {x['from']}->{x['to']}: {x['kind']}" for x in doc.get("edges", []) if not _edge_ok(x, ids)]
    return errors


def _entry_errors(e, nodes, entries):
    out = []
    if e["node"] not in nodes:
        out.append(f"entry {e['id']}: unknown node {e['node']}")
    if e["status"] not in STATUSES:
        out.append(f"entry {e['id']}: status {e['status']}")
    if e["status"] == "superseded" and e.get("superseded_by") not in entries:
        out.append(f"entry {e['id']}: superseded without a successor")
    out += [f"entry {e['id']}: conflict with unknown {c}" for c in e.get("conflicts_with", []) if c not in entries]
    out += [f"entry {e['id']}: event {h['event']}" for h in e.get("history", []) if h["event"] not in EVENTS]
    return out


def _edge_ok(x, ids):
    return x["kind"] in EDGE_KINDS and x["from"] in ids and x["to"] in ids


class Builder:
    """Collects nodes and entries; used by tests and by the tools that fill the graph from labels."""

    def __init__(self):
        self.nodes, self.entries, self.edges = [], [], []

    def node(self, name, kind, parent=None, origin="folder", turn=None):
        nid = f"n{len(self.nodes) + 1}"
        self.nodes.append({"id": nid, "kind": kind, "name": name, "parent": parent, "origin": origin, "turn": turn})
        if parent:
            self.edges.append({"from": parent, "to": nid, "kind": "contains"})
        return nid

    def entry(self, node, subject, value, turn, text=""):
        eid = f"e{len(self.entries) + 1}"
        self.entries.append(
            {
                "id": eid, "node": node, "subject": subject, "value": value, "turn": turn, "status": "new",
                "superseded_by": None, "conflicts_with": [], "source_text": text[:600],
                "history": [{"turn": turn, "event": "created", "entry": None, "node": node, "note": ""}],
            }
        )  # fmt: skip
        return eid

    def get(self, eid):
        return next(e for e in self.entries if e["id"] == eid)

    def supersede(self, old, new, turn):
        o = self.get(old)
        o["status"], o["superseded_by"] = "superseded", new
        o["history"].append({"turn": turn, "event": "superseded_by", "entry": new, "node": None, "note": ""})
        self.edges.append({"from": old, "to": new, "kind": "superseded_by"})

    def move(self, eid, node, turn, note=""):
        e = self.get(eid)
        e["history"].append({"turn": turn, "event": "moved", "entry": None, "node": node, "note": note})
        self.edges.append({"from": eid, "to": node, "kind": "moved_to"})
        e["node"], e["status"] = node, "moved"

    def conflict(self, a, b, turn):
        for x, y in ((a, b), (b, a)):
            e = self.get(x)
            e["status"] = "conflict"
            e["conflicts_with"].append(y)
            e["history"].append({"turn": turn, "event": "conflict_with", "entry": y, "node": None, "note": ""})
        self.edges.append({"from": a, "to": b, "kind": "conflict"})

    def document(self):
        return {"format": FORMAT, "nodes": self.nodes, "entries": self.entries, "edges": self.edges}


def demo_document():
    """A small graph with every status, for the viewer and the tests."""
    b = Builder()
    repo = b.node("ledgerd", "product")
    site = b.node("website", "product")
    app = b.node("app", "product")
    store = b.node("store", "module", repo)
    theme = b.node("theme", "part", app, origin="summary", turn=9)
    e1 = b.entry(store, "rounding", "half-even", 3, "Decision: invoices are rounded half-even.")
    e2 = b.entry(store, "rounding", "half-up", 40, "Reversal: round half-up from now on.")
    b.supersede(e1, e2, 40)
    e3 = b.entry(site, "header colour", "blue", 12, "Decision: the website header is blue.")
    b.entry(app, "header colour", "red", 13, "Decision: the app header is red.")
    e5 = b.entry(site, "footer colour", "teal", 20, "Decision: the footer is teal.")
    b.move(e5, theme, 31, "I mean the app, not the website")
    e6 = b.entry(store, "rates file", "rates.json", 15, "The exchange rates come from rates.json.")
    e7 = b.entry(store, "rates file", "rates.csv", 30, "Use rates.csv for the exchange rates.")
    b.conflict(e6, e7, 30)
    b.get(e3)["status"] = "duplicate"
    return b.document()


if __name__ == "__main__":
    import sys

    doc = json.load(open(sys.argv[1], encoding="utf-8"))  # noqa: SIM115
    problems = validate(doc)
    print("\n".join(problems) or "valid")
    sys.exit(1 if problems else 0)
