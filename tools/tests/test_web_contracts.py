# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Validate data/contracts/ schemas and execute Web JS formula vectors via Node."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = REPO_ROOT / "data" / "contracts"
CALC_JS = REPO_ROOT / "app" / "web" / "js" / "calc-eval.js"
CHAT_JS = REPO_ROOT / "app" / "web" / "js" / "chat.js"

NODE_RUNNER = r"""
import fs from "node:fs";
import { pathToFileURL } from "node:url";

const calcUrl = pathToFileURL(process.argv[1]).href;
const vectorsPath = process.argv[2];
const { evalCalc } = await import(calcUrl);
const doc = JSON.parse(fs.readFileSync(vectorsPath, "utf8"));

const failures = [];
for (const group of ["core", "extended"]) {
  for (const tc of doc[group] || []) {
    const prev = typeof tc.prev === "number" ? tc.prev : null;
    const res = evalCalc(tc.expression, prev);
    if (tc.ok) {
      if (!res.ok) {
        failures.push(`${group}/${tc.name}: expected ${tc.expected}, got error: ${res.error}`);
      } else if (res.formatted !== tc.expected) {
        failures.push(`${group}/${tc.name}: got ${res.formatted}, want ${tc.expected}`);
      }
    } else if (res.ok) {
      failures.push(`${group}/${tc.name}: expected error, got ${res.formatted}`);
    } else if (/not a function|TypeError/i.test(String(res.error || ""))) {
      failures.push(`${group}/${tc.name}: leaked raw JS error: ${res.error}`);
    }
  }
}

if (failures.length > 0) {
  console.error(failures.join("\n"));
  process.exit(1);
}
console.log(JSON.stringify({
  core: (doc.core || []).length,
  extended: (doc.extended || []).length,
}));
"""


def test_contract_schemas_and_vectors_are_valid_json() -> None:
    schemas = sorted((CONTRACTS_DIR / "schemas").glob("*.schema.json"))
    vectors = sorted((CONTRACTS_DIR / "vectors").glob("*.json"))
    assert len(schemas) >= 4
    assert len(vectors) >= 5

    for path in schemas:
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(doc, dict), f"{path.name} must be a JSON object"
        assert doc.get("$schema"), f"{path.name} missing $schema"
        assert doc.get("title"), f"{path.name} missing title"

    for path in vectors:
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(doc, dict), f"{path.name} must be a JSON object"
        assert doc.get("version") == 1, f"{path.name} missing version=1"


def test_web_calc_eval_matches_formula_vectors() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed in PATH")
    vectors_path = CONTRACTS_DIR / "vectors" / "formula_eval_vectors.json"
    proc = subprocess.run(
        [node, "--input-type=module", "-e", NODE_RUNNER, str(CALC_JS), str(vectors_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"calc-eval.js contract check failed:\n{proc.stderr}"
    summary = json.loads(proc.stdout)
    assert summary["core"] > 0
    assert summary["extended"] > 0


SAMPLE_SSE_FRAMES = [
    {
        "event": "start",
        "data": {
            "id": "c1",
            "title": "Chat",
            "created": "2026-12-14T10:00:00Z",
            "updated": "2026-12-14T10:00:00Z",
        },
    },
    {"event": "delta", "data": {"text": "Hello", "reasoning": ""}},
    {"event": "done", "data": {"role": "assistant", "content": "Hello", "time": "2026-12-14T10:00:01Z"}},
    {
        "event": "done",
        "data": {
            "role": "assistant",
            "content": "Summary",
            "ran": [{"text": "Searched the web", "failed": False, "auto_approved": True}],
            "citations": [{"kind": "document", "id": "doc1", "title": "Invoice", "page": 2}],
            "sources": [
                {"id": "src1", "title": "Example", "url": "https://example.com", "host": "example.com", "kind": "web"},
            ],
            "scope": "local",
            "stopped": False,
            "time": "2026-12-14T10:00:02Z",
        },
    },
    {
        "event": "tool",
        "data": {
            "summary": "Added widget",
            "failed": False,
            "changed": True,
            "auto_approved": False,
            "note_changed": True,
            "schedule_changed": False,
            "todo_changed": True,
            "citations": [{"kind": "note", "id": "Projects/Plan", "title": "Plan"}],
            "sources": [
                {"id": "s1", "title": "Docs", "url": "https://example.com/docs", "host": "example.com", "kind": "web"},
            ],
        },
    },
    {
        "event": "web_approval",
        "data": {
            "id": "wa-1",
            "kind": "search",
            "queries": ["tona release"],
            "host": "html.duckduckgo.com",
            "auto_approve": False,
            "guard_triggered": True,
            "guard_reason": "Overlap with local note",
            "guard_matches": [{"kind": "note", "title": "Private", "matched": "salary"}],
        },
    },
    {
        "event": "web_approval",
        "data": {
            "id": "wa-2",
            "kind": "fetch",
            "url": "https://example.com/a",
            "host": "example.com",
            "reason": "Read page",
        },
    },
    {
        "event": "schedule_approval",
        "data": {
            "id": "sa-1",
            "action": "add",
            "items": [
                {
                    "title": "Weekly check",
                    "kind": "agent",
                    "when_summary": "Every Friday 08:00",
                    "rrule": "FREQ=WEEKLY;BYDAY=FR",
                    "reads": "Notes",
                    "writes": "Notes",
                    "model": "Active model",
                    "expected_duration": "~45 s",
                    "missed_policy": "catch_up",
                    "prompt": "Summarize week",
                }
            ],
        },
    },
    {
        "event": "model_missing",
        "data": {
            "error": "model_missing",
            "message": "No model installed",
            "task": "chat",
            "model": {"id": "qwen3-8b", "name": "Qwen 3 8B", "state": "to_download", "size_gb": 5.2},
        },
    },
    {
        "event": "context_too_long",
        "data": {"error": "context_too_long", "message": "Too long", "lookback_enabled": True},
    },
    {"event": "error", "data": {"error": "engine_error", "message": "Stopped"}},
]


def _resolve_ref(schema: dict, node: dict) -> dict:
    ref = node.get("$ref")
    if not ref:
        return node
    assert ref.startswith("#/$defs/"), f"unsupported ref {ref}"
    return schema["$defs"][ref.split("/")[-1]]


def _match_object(schema: dict, node: dict, value: object) -> bool:
    if not isinstance(value, dict):
        return False
    if any(k not in value for k in node.get("required", [])):
        return False
    props = node.get("properties", {})
    return all(_matches_schema(schema, props[k], v) for k, v in value.items() if k in props)


def _match_scalar(expected: str, node: dict, value: object) -> bool:
    if expected == "string":
        return isinstance(value, str) and len(value) >= node.get("minLength", 0)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool) and value >= node.get("minimum", value)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= node.get("minimum", value)
    return True


def _matches_schema(schema: dict, node: dict, value: object) -> bool:
    node = _resolve_ref(schema, node)
    if "oneOf" in node:
        return sum(1 for sub in node["oneOf"] if _matches_schema(schema, sub, value)) == 1
    if "const" in node and value != node["const"]:
        return False
    if "enum" in node and value not in node["enum"]:
        return False
    expected = node.get("type", "")
    if expected == "object":
        return _match_object(schema, node, value)
    if expected == "array":
        if not isinstance(value, list):
            return False
        item_schema = node.get("items")
        return not item_schema or all(_matches_schema(schema, item_schema, x) for x in value)
    return _match_scalar(expected, node, value)


def test_sse_events_schema_covers_all_live_chat_events() -> None:
    schema = json.loads((CONTRACTS_DIR / "schemas" / "sse_events.schema.json").read_text(encoding="utf-8"))
    chat_src = CHAT_JS.read_text(encoding="utf-8")
    handled_events = set(re.findall(r'name === "([a-z_]+)"', chat_src))
    schema_events = {_resolve_ref(schema, branch)["properties"]["event"]["const"] for branch in schema["oneOf"]}
    assert handled_events <= schema_events, f"chat.js events missing from schema: {handled_events - schema_events}"
    for frame in SAMPLE_SSE_FRAMES:
        assert _matches_schema(schema, schema, frame), f"frame rejected by sse_events.schema.json: {frame}"
    assert not _matches_schema(schema, schema, {"event": "unknown_evt", "data": {}})


def test_attachment_limits_match_server():
    """The composer limits must fit the server body cap (attachments.go)."""
    js = (REPO_ROOT / "app" / "web" / "js" / "composer-attach.js").read_text()
    go = (REPO_ROOT / "app" / "internal" / "server" / "attachments.go").read_text()
    js_files = int(re.search(r"const MAX_FILES = (\d+);", js).group(1))
    mib = re.search(r"const MAX_IMAGE_BYTES = (\d+) \* 1024 \* 1024;", js)
    js_image = int(mib.group(1)) << 20
    go_files = int(re.search(r"maxAttachments\s*=\s*(\d+)", go).group(1))
    m = re.search(r"maxImageBytes\s*=\s*(\d+) << (\d+)", go)
    go_image = int(m.group(1)) << int(m.group(2))
    assert js_files == go_files
    assert js_image == go_image
