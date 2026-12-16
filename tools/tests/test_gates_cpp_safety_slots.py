# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for Rule 14 in tools/gates/cpp_safety_slots.py (through cpp_safety.check_file)."""

import cpp_safety as gate
import pytest

REL = "engine/backends/cuda/models/x/runner.h"


@pytest.mark.parametrize(
    "loop",
    [
        "for (auto& s : slots_) s.reset(st);",
        "for (SeqState& s : slots) clear(s);",
        "for (size_t i = 0; i < slots_.size(); ++i) clear(slots_[i]);",
        "for (int i = 0; i < seqs(); ++i) clear(i);",
        "for (int i = 0; i < n_seqs_; ++i) clear(i);",
    ],
)
@pytest.mark.parametrize("head", ["void recover() {", "void Runner::recover() {", "void A::B::reset() override {"])
def test_flags_all_slot_loops_in_recover_and_reset(head, loop):
    problems = gate.check_file(REL, f"{head}\n    (void)cudaGetLastError();\n    {loop}\n}}\n")
    assert len(problems) == 1
    assert f"{REL}:3:" in problems[0]
    assert "all slots" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        (REL, "void recover() {\n    slots_[cur_slot_].reset(st);\n}\n"),
        (REL, "void recover() {\n    // all slots: per-layer rings\n    for (auto& s : slots_) s.zero();\n}\n"),
        (REL, "void recover() {\n    for (auto& s : slots_) s.zero();  // all slots: one sequence\n}\n"),
        (REL, "void commit() {\n    for (auto& s : slots_) s.zero();\n}\n"),
        (REL, "void reset(int n_slots) {\n    for (int s = 0; s < n_slots_; ++s) f(s);\n}\n"),
        (REL, "void recover() {\n    for (auto& g : graphs_) g.reset();\n}\n"),
        ("engine/server/x.cpp", "void recover() {\n    for (auto& s : slots_) s.zero();\n}\n"),
        (REL, "int x = 1;\n"),
    ],
)
def test_allows_active_slot_reasoned_other_methods_and_other_dirs(rel, src):
    assert gate.check_file(rel, src) == []


def test_unterminated_body_is_still_scanned():
    assert len(gate.check_file(REL, "void recover() {\n    for (auto& s : slots_) s.zero();\n")) == 1
