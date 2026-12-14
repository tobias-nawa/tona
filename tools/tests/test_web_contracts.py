# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Validate data/contracts/ schemas and execute Web JS formula vectors via Node."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = REPO_ROOT / "data" / "contracts"
CALC_JS = REPO_ROOT / "app" / "web" / "js" / "calc-eval.js"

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
