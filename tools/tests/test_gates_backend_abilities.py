# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Backend abilities gate: the table against the code, on a small tree and on the real one."""

from pathlib import Path

import backend_abilities as gate

CORE = """class Backend {
public:
    virtual int forward() = 0;
    virtual int seqs() const { return 1; }
    virtual bool has_mtp() const { return false; }
    virtual ~Backend() = default;
};
"""
IMPL = """class FastBackend final : public backend::Backend {
public:
    int forward() override;
    int seqs() const override { return 2; }
};
"""
TABLE = """[backends."cuda/fast"]
file = "engine/backends/cuda/fast.h"
class = "FastBackend"

[abilities.seqs]
"cuda/fast" = "yes"

[abilities.has_mtp]
"cuda/fast" = "no: #1638"
"""


def tree(tmp_path: Path, table: str = TABLE, impl: str = IMPL, core: str = CORE) -> Path:
    for rel, text in (
        ("engine/core/backend.h", core),
        ("engine/core/backend_facets.h", ""),
        ("engine/backends/cuda/fast.h", impl),
        (gate.TABLE, table),
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


def test_a_matching_table_is_green(tmp_path):
    assert gate.check(tree(tmp_path)) == []


def test_override_without_yes_is_red(tmp_path):
    problems = gate.check(tree(tmp_path, table=TABLE.replace('"cuda/fast" = "yes"', '"cuda/fast" = "no: #1638"')))
    assert len(problems) == 1 and "says no but the class overrides seqs" in problems[0]


def test_yes_without_override_is_red(tmp_path):
    problems = gate.check(tree(tmp_path, table=TABLE.replace('"no: #1638"', '"yes"')))
    assert len(problems) == 1 and "says yes but the class has no override of has_mtp" in problems[0]


def test_new_optional_function_without_a_row_is_red(tmp_path):
    core = CORE.replace("virtual ~Backend", "virtual int pos() const { return 0; }\n    virtual ~Backend")
    problems = gate.check(tree(tmp_path, core=core))
    assert problems == [f"{gate.TABLE}: optional function pos has no row [abilities.pos]"]


def test_a_pure_function_needs_no_row(tmp_path):
    assert "forward" not in gate.optional_functions(tree(tmp_path))


def test_no_without_a_reason_is_red(tmp_path):
    for cell in ("no", "no:", "no:  "):
        problems = gate.check(tree(tmp_path, table=TABLE.replace("no: #1638", cell)))
        assert len(problems) == 1 and "write `yes`, or `no:" in problems[0]


def test_missing_cell_row_and_class_are_red(tmp_path):
    cut = TABLE.replace('"cuda/fast" = "yes"\n', "")
    assert "the cell is missing" in gate.check(tree(tmp_path, table=cut))[0]
    stale = TABLE + '\n[abilities.gone]\n"cuda/fast" = "yes"\n'
    assert "names no optional function" in gate.check(tree(tmp_path, table=stale))[0]
    other = IMPL + IMPL.replace("FastBackend", "SlowBackend")
    assert "class SlowBackend" in gate.check(tree(tmp_path, impl=other))[0]


def test_the_generated_table_names_every_no(tmp_path):
    text = gate.render(tree(tmp_path))
    assert "| `has_mtp` | no |" in text and "- `has_mtp`, #1638: cuda/fast" in text


def test_the_real_tree_matches_its_table_and_the_doc():
    root = Path(__file__).resolve().parents[2]
    assert gate.check(root) == []
    assert (root / gate.DOC).read_text(encoding="utf-8") == gate.render(root), "run backend_abilities.py --write"


def test_an_override_that_only_refuses_the_call_counts_as_no(tmp_path):
    stub = IMPL.replace(
        "int seqs() const override { return 2; }", 'bool has_mtp() const override { unsupported("MTP"); }'
    )
    yes_cell = TABLE.replace('"cuda/fast" = "yes"', '"cuda/fast" = "no: #1638"').replace(
        '[abilities.has_mtp]\n"cuda/fast" = "no: #1638"', '[abilities.has_mtp]\n"cuda/fast" = "yes"'
    )
    problems = gate.check(tree(tmp_path, impl=stub, table=yes_cell))
    assert len(problems) == 1 and "says yes but the class has no override of has_mtp" in problems[0]
    assert (
        gate.check(tree(tmp_path, impl=stub, table=TABLE.replace('"cuda/fast" = "yes"', '"cuda/fast" = "no: #1638"')))
        == []
    )
