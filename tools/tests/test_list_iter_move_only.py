# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/gates/list_iter_move_only.py."""

import list_iter_move_only as gate
from conftest import commit_all, write


def test_catches_copyable_struct_with_direct_list_iterator():
    src = """\
struct BadCache {
    std::list<int> lru;
    std::list<int>::iterator cur;
};
"""
    problems = gate.check_file("engine/core/bad.h", src)
    assert len(problems) == 1
    assert "BadCache" in problems[0]


def test_catches_nested_unordered_map_of_list_iterator():
    src = """\
class BadOrder {
    std::list<std::pair<int, int>> lru_;
    std::unordered_map<int, std::list<std::pair<int, int>>::const_iterator> where_;
};
"""
    problems = gate.check_file("engine/core/bad.h", src)
    assert len(problems) == 1
    assert "BadOrder" in problems[0]


def test_catches_aliased_list_and_aliased_iterator():
    src = """\
using IntList = std::list<int>;
using It = IntList::iterator;
struct BadAliased {
    std::vector<It> items;
};
struct BadClassAlias {
    using Where = std::unordered_map<int, std::pair<int, std::list<int>::iterator>>;
    Where where;
};
"""
    problems = gate.check_file("engine/core/bad.h", src)
    assert len(problems) == 2
    assert any("BadAliased" in p for p in problems)
    assert any("BadClassAlias" in p for p in problems)


def test_passes_when_copy_ctor_and_assign_are_deleted_or_noncopyable_base():
    src = """\
struct GoodOrder {
    using Where = std::unordered_map<int, std::pair<int, std::list<int>::iterator>>;
    GoodOrder() = default;
    GoodOrder(const GoodOrder&) = delete;
    GoodOrder& operator=(const GoodOrder&) = delete;
    GoodOrder(GoodOrder&&) = default;
    GoodOrder& operator=(GoodOrder&&) = default;
    std::list<int> lru;
    Where where;
};

struct GoodInherited : private NonCopyable {
    std::list<int>::iterator it;
};
"""
    assert gate.check_file("engine/core/good.h", src) == []


def test_requires_both_copy_ctor_and_copy_assign_deleted():
    src = """\
struct HalfDeleted {
    HalfDeleted(const HalfDeleted&) = delete;
    std::list<int>::iterator it;
};
"""
    problems = gate.check_file("engine/core/half.h", src)
    assert len(problems) == 1
    assert "HalfDeleted" in problems[0]


def test_ignores_methods_returning_list_iterator_and_plain_list_members():
    src = """\
class PlainLru {
public:
    using List = std::list<int>;
    List::iterator insert(int e) { return list_.insert(list_.begin(), e); }
    void erase(List::iterator it) { list_.erase(it); }
private:
    List list_;
};
"""
    assert gate.check_file("engine/core/plain.h", src) == []


def test_checks_nested_struct_independently_of_enclosing_class():
    src = """\
class Outer {
public:
    Outer(const Outer&) = delete;
    Outer& operator=(const Outer&) = delete;
private:
    struct InnerBad {
        std::list<int> lru;
        std::unordered_map<int, std::list<int>::iterator> where;
    };
    std::vector<InnerBad> layers_;
};
"""
    problems = gate.check_file("engine/core/nested.h", src)
    assert len(problems) == 1
    assert "InnerBad" in problems[0]


def test_catches_namespace_aliased_and_brace_initialized_member():
    src = """\
namespace tona::cache {
using It = std::list<int>::iterator;
struct BadBrace {
    It cur{};
};
}
"""
    problems = gate.check_file("engine/core/ns_bad.h", src)
    assert len(problems) == 1
    assert "BadBrace" in problems[0]


def test_catches_template_base_and_multiple_inheritance():
    src = """\
struct BadTemplated : Base<int> {
    std::list<int>::iterator it;
};
struct BadMulti : public A<int, double>, private B {
    std::list<int>::const_iterator it;
};
struct GoodMultiNonCopyable : public Base<int>, private NonCopyable {
    std::list<int>::iterator it;
};
"""
    problems = gate.check_file("engine/core/bases.h", src)
    assert len(problems) == 2
    assert any("BadTemplated" in p for p in problems)
    assert any("BadMulti" in p for p in problems)


def test_handles_final_classes_without_capturing_final_as_name():
    src = """\
struct BadFinal final {
    std::list<int>::iterator it;
};
class GoodFinal final : public Base<int> {
public:
    GoodFinal(const GoodFinal&) = delete;
    GoodFinal& operator=(const GoodFinal&) = delete;
private:
    std::list<int>::iterator it_;
};
"""
    problems = gate.check_file("engine/core/final_cls.h", src)
    assert len(problems) == 1
    assert "BadFinal" in problems[0]
    assert "final stores" not in problems[0]


def test_catches_anonymous_nested_struct_and_union_members():
    src = """\
struct OuterBad {
    struct {
        std::list<int>::iterator it;
    } inner;
};
struct OuterUnionBad {
    union {
        std::list<int>::iterator it;
        int tag;
    } slot;
};
struct OuterGood {
    OuterGood(const OuterGood&) = delete;
    OuterGood& operator=(const OuterGood&) = delete;
    struct {
        std::list<int>::iterator it;
    } inner;
};
"""
    problems = gate.check_file("engine/core/anon.h", src)
    assert len(problems) == 2
    assert any("OuterBad" in p for p in problems)
    assert any("OuterUnionBad" in p for p in problems)


def test_cli_runs_on_repo(repo):
    write(
        repo,
        "engine/core/ok.h",
        "struct Ok { Ok(const Ok&) = delete; Ok& operator=(const Ok&) = delete; std::list<int>::iterator it; };\n",
    )
    commit_all(repo)
    assert gate.main([]) == 0

    write(repo, "installer/core/bad.h", "struct Bad { std::list<int>::iterator it; };\n")
    commit_all(repo)
    assert gate.main([]) == 1


def test_cpp14_digit_separator_does_not_swallow_following_list_iterator_member():
    src = """\
struct BadWithDigitSep {
    int cap = 100'000; std::list<int>::iterator it;
};
struct BadWithHexSep {
    int mask = 0x1'000;
    std::list<int>::iterator cur;
};
"""
    problems = gate.check_file("engine/core/sep.h", src)
    assert len(problems) == 2
    assert "engine/core/sep.h:1: BadWithDigitSep" in problems[0]
    assert "engine/core/sep.h:4: BadWithHexSep" in problems[1]


def test_unterminated_literal_preserves_line_numbers():
    src = 'const char* broken = "oops\nstruct BadLine {\n    std::list<int>::iterator it;\n};\n'
    problems = gate.check_file("engine/core/unclosed.h", src)
    assert len(problems) == 1
    assert "engine/core/unclosed.h:2: BadLine" in problems[0]
