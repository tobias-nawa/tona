// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// core/memory/page_pool.h: every page in exactly one place, a move keeps its handle, a batch that stopped is undone.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include "core/memory/page_lend.h"
#include "core/memory/page_pool.h"
#include "core/memory/pool_support.h"
#include "testing/test_support.h"

namespace {

using namespace tona::backend;

// Every handle appears once, in a range or in the free list
bool books_ok(const PagePool& p, int ranges) {
    std::vector<int> seen(static_cast<size_t>(p.total()), 0);
    int held = p.free_pages();
    for (int r = 0; r < ranges; ++r) {
        held += p.mapped(r);
        for (int i = 0; i < p.mapped(r); ++i) ++seen[static_cast<size_t>(p.handle_at(r, i))];
    }
    const int in_ranges = std::accumulate(seen.begin(), seen.end(), 0);
    return held == p.total() && in_ranges == held - p.free_pages() &&
           std::all_of(seen.begin(), seen.end(), [](int c) { return c <= 1; });
}

void test_take_give_and_limits() {
    PagePool p(8);
    const int a = p.add_range(6), b = p.add_range(4);
    std::vector<PageOp> ops;
    EXPECT(p.take(a, 5, ops) && ops.size() == 5 && p.mapped(a) == 5 && p.free_pages() == 3);
    p.commit();
    ops.clear();
    EXPECT(!p.take(a, 2, ops));  // the range holds 6
    EXPECT(!p.take(b, 4, ops));  // the pool has 3 left
    EXPECT(ops.empty() && p.mapped(b) == 0);
    EXPECT(p.take(b, 3, ops));
    p.commit();
    ops.clear();
    EXPECT(p.give(a, 2, ops) && ops.size() == 2 && ops[0].kind == PageOp::Unmap);
    EXPECT(ops[0].index == 4 && ops[1].index == 3);  // the tail first
    p.commit();
    EXPECT(p.mapped(a) == 3 && p.free_pages() == 2 && books_ok(p, 2));
}

void test_move_keeps_handles() {
    PagePool p(6);
    const int a = p.add_range(6), b = p.add_range(6);
    std::vector<PageOp> ops;
    EXPECT(p.take(a, 6, ops));
    p.commit();
    std::vector<int> last3 = {p.handle_at(a, 3), p.handle_at(a, 4), p.handle_at(a, 5)};
    ops.clear();
    EXPECT(p.move(a, b, 3, ops) && ops.size() == 6);
    p.commit();
    EXPECT(p.free_pages() == 0 && p.mapped(a) == 3 && p.mapped(b) == 3);
    for (size_t i = 0; i < 3; ++i) {
        EXPECT(ops[i].kind == PageOp::Unmap && ops[3 + i].kind == PageOp::Map);  // every unmap before the maps
        EXPECT(ops[i].handle == ops[3 + i].handle);
    }
    for (int i = 0; i < 3; ++i) EXPECT(std::count(last3.begin(), last3.end(), p.handle_at(b, i)) == 1);
    EXPECT(books_ok(p, 2));
    ops.clear();
    EXPECT(!p.move(a, a, 1, ops) && !p.move(a, b, 4, ops));
}

void test_rollback_after_a_stopped_batch() {
    PagePool p(6);
    const int a = p.add_range(6), b = p.add_range(6);
    std::vector<PageOp> ops, undo;
    EXPECT(p.take(a, 6, ops));
    p.commit();
    const int h5 = p.handle_at(a, 5);
    ops.clear();
    EXPECT(p.move(a, b, 2, ops));
    EXPECT(p.open());
    p.rollback(3, undo);  // 2 unmaps and 1 map were made
    EXPECT(undo.size() == 3 && undo[0].kind == PageOp::Unmap && undo[0].range == b);
    EXPECT(undo[1].kind == PageOp::Map && undo[2].kind == PageOp::Map && undo[1].range == a);
    EXPECT(p.mapped(a) == 6 && p.mapped(b) == 0 && p.handle_at(a, 5) == h5 && !p.open());
    EXPECT(books_ok(p, 2));
}

void test_many_moves_keep_the_books() {
    PagePool p(40);
    p.add_range(40), p.add_range(40), p.add_range(40);
    std::vector<PageOp> ops;
    uint32_t x = 12345;
    const auto rnd = [&](uint32_t n) { return (x = x * 1664525u + 1013904223u) / 65536 % n; };
    for (int step = 0; step < 2000; ++step) {
        ops.clear();
        const int from = static_cast<int>(rnd(3)), to = static_cast<int>(rnd(3)), n = static_cast<int>(rnd(5));
        switch (rnd(3)) {
            case 0:
                p.take(to, n, ops);
                break;
            case 1:
                p.give(from, n, ops);
                break;
            default:
                p.move(from, to, n, ops);
                break;
        }
        if (p.open()) p.commit();
        EXPECT(books_ok(p, 3));
    }
}

// A long chat holds the pool: the cache has most pages, the slots of every layer are few, none is free. A page arrives:
// the reader's loan comes out of the last layers' slots, as many layers as it needs, and goes back after the page
void test_loan_limits(PagePool& p, int loan_range, const std::vector<int>& donors, const std::vector<int>& layer,
                      int kv);

void test_loan_in_a_long_chat() {
    PagePool p(40);
    std::vector<int> layer;
    layer.reserve(6);
    for (int l = 0; l < 6; ++l) layer.push_back(p.add_range(20));
    const int kv = p.add_range(40), loan_range = p.add_range(20);
    std::vector<PageOp> ops;
    for (const int r : layer) p.take(r, 3, ops);  // 3 pages of slots a layer: few
    p.take(kv, 22, ops);                          // the chat's cache
    p.commit();
    EXPECT(p.free_pages() == 0);
    const std::vector<int> donors = {layer[5], layer[4], layer[3], layer[2], layer[1], layer[0]};
    const std::vector<int> keep(6, 0);
    Loan loan;
    ops.clear();
    EXPECT(lend(p, {loan_range, 7, donors, keep}, ops, loan));
    EXPECT(p.mapped(loan_range) == 7 && p.mapped(layer[5]) == 0 && p.mapped(layer[4]) == 0 && p.mapped(layer[3]) == 2);
    EXPECT(loan.from_free == 0 && loan.donors.size() == 3 && loan.donors[2].second == 1);
    EXPECT(ops.size() == 14 && ops[0].kind == PageOp::Unmap && ops[7].kind == PageOp::Map);  // every unmap first
    EXPECT(books_ok(p, 8));
    ops.clear();
    EXPECT(unlend(p, loan, ops));
    EXPECT(p.mapped(loan_range) == 0 && p.mapped(layer[5]) == 3 && p.mapped(layer[4]) == 3 && p.mapped(layer[3]) == 3);
    EXPECT(books_ok(p, 8));
    test_loan_limits(p, loan_range, donors, layer, kv);
}

void test_loan_limits(PagePool& p, int loan_range, const std::vector<int>& donors, const std::vector<int>& layer,
                      int kv) {
    const std::vector<int> keep(6, 0);
    Loan loan;
    std::vector<PageOp> ops;
    ops.clear();  // more than the layers hold: no loan, nothing changed
    EXPECT(!lend(p, {loan_range, 19, donors, keep}, ops, loan) && ops.empty() && p.mapped(layer[0]) == 3);
    EXPECT(
        !lend(p, {loan_range, 13, donors, std::vector<int>(6, 1)}, ops, loan));  // a donor that keeps pages gives fewer
    std::vector<PageOp> o2;                                                      // free pages are used first
    p.give(kv, 4, o2);
    p.commit();
    EXPECT(lend(p, {loan_range, 6, donors, keep}, ops, loan) && loan.from_free == 4 && loan.donors.size() == 1);
    EXPECT(loan.donors[0].first == layer[5] && loan.donors[0].second == 2 && books_ok(p, 8));
}

void test_pages_move_support() {
    EXPECT(pages_move(true, false) && !pages_move(false, false) && !pages_move(true, true));
}

}  // namespace

int main() {
    test_take_give_and_limits();
    test_move_keeps_handles();
    test_rollback_after_a_stopped_batch();
    test_many_moves_keep_the_books();
    test_loan_in_a_long_chat();
    test_pages_move_support();
    return tona::test::finish("page_pool");
}
