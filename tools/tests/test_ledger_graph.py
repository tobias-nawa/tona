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
