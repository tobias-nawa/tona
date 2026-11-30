import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compaction"))
import ledger_graph as lg
import ledger_view


def test_demo_document_is_valid_and_covers_every_status():
    doc = lg.demo_document()
    assert lg.validate(doc) == []
    assert {e["status"] for e in doc["entries"]} == lg.STATUSES
    assert {x["kind"] for x in doc["edges"]} == lg.EDGE_KINDS


def test_validate_names_broken_references():
    doc = lg.demo_document()
    doc["entries"][0]["superseded_by"] = "e99"
    doc["entries"][1]["node"] = "n99"
    doc["edges"].append({"from": "e1", "to": "zz", "kind": "conflict"})
    problems = lg.validate(doc)
    assert any("superseded without a successor" in p for p in problems)
    assert any("unknown node n99" in p for p in problems)
    assert any("e1->zz" in p for p in problems)


def test_a_moved_entry_keeps_its_old_place_in_the_history():
    doc = lg.demo_document()
    moved = next(e for e in doc["entries"] if e["status"] == "moved")
    assert [h["event"] for h in moved["history"]] == ["created", "moved"]
    assert moved["history"][0]["node"] != moved["node"]


def test_viewer_embeds_the_data_without_a_script_end_and_loads_nothing_from_the_network():
    doc = lg.demo_document()
    doc["entries"][0]["source_text"] = "text </script><b>x</b>"
    html = ledger_view.embed(doc, (Path(lg.__file__).parent / "ledger_view.html").read_text(encoding="utf-8"))
    assert html.count("</script>") == 2 and "__LEDGER_JSON__" not in html
    assert json.loads(html.split('type="application/json">')[1].split("</script>")[0].replace("<\\/", "</")) == doc
    template = (Path(lg.__file__).parent / "ledger_view.html").read_text(encoding="utf-8")
    assert "http://" not in template.replace("http://www.w3.org/2000/svg", "") and "https://" not in template
    assert "src=" not in template and "<link" not in template


def _restructure_doc():
    b = lg.Builder()
    root = b.node("shop", "product")
    inv = b.node("invoices", "module", root)
    pay = b.node("payments", "module", root)
    cart = b.node("cart", "module", root)
    basket = b.node("basket", "module", root)
    e = {
        "rd": b.entry(inv, "rounding", "half-even", 1),
        "lm": b.entry(pay, "limit", "100", 2),
        "c1": b.entry(cart, "total", "gross", 3),
        "b1": b.entry(basket, "total", "net", 4),
    }
    return b.document(), dict(root=root, inv=inv, pay=pay, cart=cart, basket=basket), e


def test_insert_parent_merge_and_split_keep_every_entry_and_undo_restores_the_document():
    import copy

    doc, n, e = _restructure_doc()
    before = copy.deepcopy(doc)
    ev1 = {
        "id": "v1",
        "turn": 10,
        "op": "insert_parent",
        "args": {"id": "n90", "name": "checkout", "children": [n["inv"], n["pay"]]},
    }
    ev2 = {"id": "v2", "turn": 11, "op": "merge", "args": {"keep": n["cart"], "drop": n["basket"]}}
    ev3 = {
        "id": "v3",
        "turn": 12,
        "op": "split",
        "args": {"node": n["cart"], "into": [{"id": "n91", "name": "gross", "entries": [e["c1"]]}]},
    }
    for ev in (ev1, ev2, ev3):
        lg.apply_event(doc, ev)
    assert lg.validate(doc) == []
    assert {x["id"] for x in doc["entries"]} == set(e.values())
    names = {n["id"]: n["name"] for n in doc["nodes"]}
    assert names[next(x for x in doc["nodes"] if x["id"] == n["inv"])["parent"]] == "checkout"
    assert lg.survivor(doc, n["basket"]) == n["cart"]
    assert next(x for x in doc["entries"] if x["id"] == e["b1"])["node"] == n["cart"]
    moved = next(x for x in doc["entries"] if x["id"] == e["c1"])
    assert moved["node"] == "n91" and "restructure v3" in moved["history"][-1]["note"]
    for ev in (ev3, ev2, ev1):
        lg.undo_event(doc, ev)
    for x in doc["entries"]:
        x["history"] = [h for h in x["history"] if h["event"] == "created"]
    assert doc == before | {"events": []}


def test_insert_parent_refuses_children_of_different_parents():
    doc, n, _ = _restructure_doc()
    sub = {
        "id": "v1",
        "turn": 1,
        "op": "add_node",
        "args": {"id": "n80", "kind": "part", "name": "x", "parent": n["inv"]},
    }
    lg.apply_event(doc, sub)
    bad = {
        "id": "v2",
        "turn": 2,
        "op": "insert_parent",
        "args": {"id": "n81", "name": "y", "children": ["n80", n["pay"]]},
    }
    try:
        lg.apply_event(doc, bad)
    except ValueError as err:
        assert "different parents" in str(err)
    else:
        raise AssertionError("no error")


def test_score_restructure_counts_lost_and_misattached_entries():
    doc, n, _ = _restructure_doc()
    lg.apply_event(doc, {"id": "v1", "turn": 5, "op": "merge", "args": {"keep": n["cart"], "drop": n["basket"]}})
    lg.apply_event(
        doc,
        {
            "id": "v2",
            "turn": 6,
            "op": "insert_parent",
            "args": {"id": "n90", "name": "checkout", "children": [n["inv"], n["pay"]]},
        },
    )
    expected = [
        {"value": "half-even", "scope": "invoices"},
        {"value": "100", "scope": "checkout"},
        {"value": "net", "scope": "basket", "aliases": ["cart"]},
        {"value": "gross", "scope": "payments"},
        {"value": "missing", "scope": "shop"},
    ]
    assert lg.score_restructure(doc, expected) == {"lost": 1, "misattached": 1, "entries": 5}
