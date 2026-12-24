# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""tools/gates/backend_features.py: rows for features that are no interface function."""

import importlib.util
from pathlib import Path

GATE = Path(__file__).resolve().parents[1] / "gates" / "backend_features.py"
spec = importlib.util.spec_from_file_location("backend_features", GATE)
gate = importlib.util.module_from_spec(spec)
import sys  # noqa: E402

sys.path.insert(0, str(GATE.parent))
spec.loader.exec_module(gate)

TABLE = """
[features.cache]
title = "A cache"
shared = ["core/memory/cache.h"]
hip = "yes: backends/hip/a.h :: Cache"
cuda = "no: not built yet (#1638)"
metal = "no: unified memory"
"""


def tree(tmp_path, table=TABLE, hip_includes=("core/memory/cache.h",), a_text="struct Cache {};"):
    (tmp_path / "data/contracts").mkdir(parents=True)
    (tmp_path / "data/contracts/backend_features.toml").write_text(table)
    (tmp_path / "engine/core/memory").mkdir(parents=True)
    (tmp_path / "engine/core/memory/cache.h").write_text("")
    (tmp_path / "engine/backends/hip").mkdir(parents=True)
    (tmp_path / "engine/backends/cuda").mkdir(parents=True)
    (tmp_path / "engine/backends/metal").mkdir(parents=True)
    includes = "".join(f'#include "{h}"\n' for h in hip_includes)
    (tmp_path / "engine/backends/hip/a.h").write_text(includes + a_text)
    return tmp_path


def test_a_complete_table_is_green(tmp_path):
    assert gate.check(tree(tmp_path)) == []


def test_a_yes_without_its_token_is_red(tmp_path):
    problems = gate.check(tree(tmp_path, a_text="struct Other {};"))
    assert len(problems) == 1 and "does not contain Cache" in problems[0]


def test_a_yes_with_a_missing_file_is_red(tmp_path):
    table = TABLE.replace("backends/hip/a.h", "backends/hip/gone.h")
    assert "does not exist" in gate.check(tree(tmp_path, table=table))[0]


def test_a_no_without_a_reason_is_red(tmp_path):
    table = TABLE.replace('"no: unified memory"', '"no:"')
    assert "write `yes" in gate.check(tree(tmp_path, table=table))[0]


def test_a_missing_cell_is_red(tmp_path):
    table = TABLE.replace('metal = "no: unified memory"\n', "")
    assert "missing cell" in gate.check(tree(tmp_path, table=table))[0]


def test_a_header_only_one_backend_uses_needs_a_row(tmp_path):
    table = TABLE.replace('shared = ["core/memory/cache.h"]', "shared = []")
    problems = gate.check(tree(tmp_path, table=table))
    assert len(problems) == 1 and "core/memory/cache.h is included by hip only" in problems[0]


def test_a_header_two_backends_use_needs_no_row(tmp_path):
    root = tree(tmp_path, table=TABLE.replace('shared = ["core/memory/cache.h"]', "shared = []"))
    (root / "engine/backends/cuda/b.h").write_text('#include "core/memory/cache.h"\n')
    assert gate.check(root) == []


def test_a_row_naming_a_missing_header_is_red(tmp_path):
    table = TABLE.replace('"core/memory/cache.h"]', '"core/memory/cache.h", "core/memory/gone.h"]')
    assert "gone.h does not exist" in gate.check(tree(tmp_path, table=table))[0]


def test_the_real_table_is_green_and_its_doc_current():
    root = Path(__file__).resolve().parents[2]
    assert gate.check(root) == []
    assert (root / gate.DOC).read_text(encoding="utf-8") == gate.render(root)
