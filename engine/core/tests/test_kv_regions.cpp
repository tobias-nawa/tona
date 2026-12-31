// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Rows of the one KV buffer for two conversations and a page reader (memory/kv_regions.h): placement in the free end,
// growth into the neighbor, a move down to row 0, and the loud failure of a pass that crosses the border.
#include <string>

#include "core/memory/kv_regions.h"
#include "testing/test_support.h"

using namespace tona::test;
using tona::backend::KvGrow;
using tona::backend::KvRegions;
using tona::backend::KvSeg;

namespace {

constexpr int kA = 0, kB = 1, kReader = 100;
constexpr int64_t kTotal = 8192;

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::logic_error&) {
        return true;
    }
    return false;
}

// The segments tile the buffer: contiguous, aligned, no owner twice
void expect_tiled(const KvRegions& r) {
    int64_t at = 0;
    for (const KvSeg& s : r.segments()) {
        EXPECT(s.row0 == at && s.row0 % 64 == 0 && s.rows > 0 && s.used <= s.rows);
        at += s.rows;
    }
    EXPECT(at == r.total_rows());
}

void test_a_lone_chat_has_all_rows() {
    KvRegions r(kTotal);
    const auto a = r.place(kA);
    EXPECT(a && a->row0 == 0 && a->rows == kTotal);
    EXPECT(!r.place(kA));
    expect_tiled(r);
}

// B starts in the free end so that both keep the same room beyond what A has written
void test_second_chat_takes_the_free_end() {
    KvRegions r(kTotal);
    r.place(kA);
    r.note_used(kA, 1000);
    const auto b = r.place(kB);
    EXPECT(b.has_value());
    if (!b) return;
    EXPECT(b->row0 == 4608 && b->rows == kTotal - 4608);  // 1000 + (8192 - 1000) / 2 = 4596, up to the next tile
    const auto a = r.find(kA);
    EXPECT(a != nullptr);
    if (!a) return;
    EXPECT(a->rows == 4608);
    expect_tiled(r);
    // the two keep about the same room
    const int64_t room_a = a->rows - 1000, room_b = b->rows;
    EXPECT(std::abs(room_a - room_b) <= int64_t{2} * 64);
}

// A pass whose width crosses the border fails before anything is written
void test_a_pass_over_the_border_fails_loudly() {
    KvRegions r(kTotal);
    r.place(kA);
    r.note_used(kA, 4000);
    r.place(kB);
    const int64_t cap_a = r.find(kA)->rows;
    r.check_span(kA, 4000, cap_a - 4000);                               // up to the last row of A
    EXPECT(throws([&] { r.check_span(kA, 4000, cap_a - 4000 + 1); }));  // one row over the border
    EXPECT(throws([&] { r.check_span(kA, cap_a - 8, 512); }));          // a prefill chunk across it
    EXPECT(throws([&] { r.note_used(kA, cap_a + 1); }));
    EXPECT(throws([&] { r.check_span(7, 0, 1); }));  // an owner without rows
    EXPECT(throws([&] { r.check_span(kA, INT64_MAX - 10, 20); }));
    EXPECT(throws([&] { r.check_span(kA, 10, INT64_MAX); }));
    r.check_span(kB, 0, r.find(kB)->rows);
    EXPECT(throws([&] { r.check_span(kB, 0, r.find(kB)->rows + 1); }));  // past the end of the buffer
}

// A grows into B: B is the one to leave, then A has the whole buffer
void test_a_grows_into_b() {
    KvRegions r(kTotal);
    r.place(kA);
    r.note_used(kA, 1000);
    r.place(kB);
    const int64_t cap = r.find(kA)->rows;
    EXPECT(r.grow(kA, cap).kind == KvGrow::Ok);
    const KvGrow g = r.grow(kA, cap + 1);
    EXPECT(g.kind == KvGrow::Evict && g.victim == kB);
    r.release(kB);
    EXPECT(r.grow(kA, cap + 1).kind == KvGrow::Ok && r.find(kA)->rows == kTotal);
    EXPECT(r.grow(kA, kTotal + 1).kind == KvGrow::Full);
    expect_tiled(r);
}

// B stays alone in the high region and needs more than it holds: it moves down to row 0
void test_b_moves_to_row_zero() {
    KvRegions r(kTotal);
    r.place(kA);
    r.note_used(kA, 1000);
    r.place(kB);
    r.note_used(kB, 3000);
    const int64_t cap_b = r.find(kB)->rows;
    const KvGrow need_room = r.grow(kB, cap_b + 1);
    EXPECT(need_room.kind == KvGrow::Evict && need_room.victim == kA);
    r.release(kA);
    const KvGrow m = r.grow(kB, cap_b + 1);
    EXPECT(m.kind == KvGrow::Move && m.move.from == 4608 && m.move.to == 0 && m.move.rows == 3000);
    EXPECT(r.find(kB)->row0 == 0 && r.find(kB)->rows == kTotal && r.find(kB)->used == 3000);
    EXPECT(r.grow(kB, cap_b + 1).kind == KvGrow::Ok);
    expect_tiled(r);
}

// A lone chat in a high region moves to row 0 at the next pause even when its rows would suffice; with two owners it
// stays
void test_lone_chat_moves_to_the_front() {
    KvRegions r(kTotal);
    r.place(kA);
    r.note_used(kA, 1000);
    r.place(kB);
    r.note_used(kB, 3000);
    EXPECT(r.grow(kB, 3001).kind == KvGrow::Ok && r.find(kB)->row0 > 0);
    r.release(kA);
    const KvGrow m = r.grow(kB, 3001);
    EXPECT(m.kind == KvGrow::Move && m.move.to == 0 && m.move.rows == 3000 && m.move.from > 0);
    EXPECT(r.find(kB)->row0 == 0 && r.find(kB)->rows == kTotal);
    EXPECT(r.grow(kB, 3001).kind == KvGrow::Ok);
    expect_tiled(r);
}

// A new chat takes a free start in front of a lone high owner; the page reader gets the free end the same way
void test_free_start_and_page_reader() {
    KvRegions r(kTotal);
    r.place(kA);
    r.note_used(kA, 1000);
    r.place(kB);
    r.release(kA);
    const auto c = r.place(kA);
    EXPECT(c && c->row0 == 0 && c->rows == 4608);
    r.release(kA);
    r.release(kB);
    expect_tiled(r);
    EXPECT(r.segments().size() == 1 && r.segments()[0].owner < 0);
    r.place(kA);
    r.note_used(kA, 6000);
    const auto reader = r.place(kReader);  // what is left above A: 2192 rows, upper half
    const auto a = r.find(kA);
    EXPECT(reader.has_value() && a != nullptr);
    if (!reader || !a) return;
    EXPECT(reader->row0 >= 6000 && reader->row0 % 64 == 0);
    EXPECT(a->row0 + a->rows == reader->row0);
    expect_tiled(r);
    EXPECT(throws([&] { r.check_span(kA, 6000, kTotal - 6000); }));  // the reader's rows are not A's
}

// No room for another region: place says so and nothing changes
void test_full_buffer_has_no_room() {
    KvRegions r(kTotal);
    r.place(kA);
    r.note_used(kA, kTotal - 100);
    EXPECT(!r.place(kB));
    r.note_used(kA, kTotal);
    EXPECT(!r.place(kB));
    expect_tiled(r);
}

// A total that is no multiple of the tile loses no row: a lone chat has all of it, the second region starts aligned
// and the last one ends at the last row
void test_total_without_alignment() {
    for (int64_t total : {int64_t{92117}, int64_t{100}, int64_t{255}, int64_t{256}, int64_t{257}, int64_t{1}}) {
        KvRegions r(total);
        EXPECT(r.total_rows() == total);
        const auto a = r.place(kA);
        EXPECT(a && a->row0 == 0 && a->rows == total);
        r.check_span(kA, 0, total);
        EXPECT(throws([&] { r.check_span(kA, 0, total + 1); }));
        r.note_used(kA, total / 4);
        const auto b = r.place(kB);
        if (total < 128) {
            EXPECT(!b);  // two tiles do not fit
        } else if (total >= 512) {
            EXPECT(b && b->row0 % 64 == 0 && b->row0 + b->rows == total);
        } else if (b) {
            EXPECT(b->row0 % 64 == 0 && b->row0 + b->rows == total);
        }
        int64_t at = 0;
        for (const KvSeg& s : r.segments()) EXPECT(s.row0 == at), at += s.rows;
        EXPECT(at == total);
        if (b) {
            r.release(kB);
            EXPECT(r.find(kA)->rows == total);
        }
    }
}

}  // namespace

// fits() answers like grow() would and changes nothing: no room while the other chat sits behind, room after it left
void test_fits_is_read_only() {
    KvRegions r(kTotal);
    EXPECT(r.fits(kA, kTotal) && !r.find(kA));  // a lone chat: all rows, and the question placed nothing
    r.place(kA);
    r.note_used(kA, 1000);
    r.place(kB);
    const int64_t cap_a = r.find(kA)->rows;
    const auto before = r.segments();
    EXPECT(r.fits(kA, cap_a));
    EXPECT(!r.fits(kA, cap_a + 1));  // B is in the way
    EXPECT(!r.fits(kB, r.find(kB)->rows + 1));
    EXPECT(!r.fits(kA, kTotal + 1));
    EXPECT(r.segments().size() == before.size() && r.segments()[0].rows == before[0].rows);
    r.release(kB);
    EXPECT(r.fits(kA, cap_a + 1) && r.fits(kA, kTotal));
    r.release(kA);
    EXPECT(r.fits(kB, 100));  // an owner without rows: placed on the copy
}

int main() {
    return guard("kv_regions", [&] {
        return run("kv_regions", [&] {
            test_a_lone_chat_has_all_rows();
            test_second_chat_takes_the_free_end();
            test_a_pass_over_the_border_fails_loudly();
            test_a_grows_into_b();
            test_b_moves_to_row_zero();
            test_lone_chat_moves_to_the_front();
            test_free_start_and_page_reader();
            test_full_buffer_has_no_room();
            test_total_without_alignment();
            test_fits_is_read_only();
        });
    });
}
