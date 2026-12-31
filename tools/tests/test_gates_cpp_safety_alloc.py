# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Allocator rule of cpp_safety: allocate_at_least goes with allocate."""

import cpp_safety_alloc as gate

PATH = "engine/core/x.h"


def test_override_without_allocate_at_least_is_a_violation():
    code = "template <class T>\nstruct Mine : std::allocator<T> {\n    T* allocate(size_t n);\n};\n"
    problems = gate.check_allocate_at_least(PATH, code)
    assert len(problems) == 1 and ":2:" in problems[0]


def test_deallocate_alone_counts():
    code = "struct Mine : std::allocator<int> {\n    void deallocate(int* p, size_t n);\n};\n"
    assert len(gate.check_allocate_at_least(PATH, code)) == 1


def test_base_template_parameter_counts():
    code = "template <class T, class Base>\nstruct Fresh : Base {\n    T* allocate(size_t n);\n};\n"
    assert len(gate.check_allocate_at_least(PATH, code)) == 1


def test_with_allocate_at_least_is_fine():
    code = (
        "template <class T>\nstruct Mine : std::allocator<T> {\n    T* allocate(size_t n);\n"
        "    auto allocate_at_least(size_t n);\n};\n"
    )
    assert gate.check_allocate_at_least(PATH, code) == []


def test_allocator_that_changes_only_construct_is_fine():
    code = "template <class T>\nstruct Init : std::allocator<T> {\n    void construct(T* p);\n};\n"
    assert gate.check_allocate_at_least(PATH, code) == []


def test_other_trees_are_not_scanned():
    code = "struct Mine : std::allocator<int> {\n    int* allocate(size_t n);\n};\n"
    assert gate.check_allocate_at_least("app/x.h", code) == []
