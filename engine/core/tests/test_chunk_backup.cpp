// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// core/memory/chunk_backup.h: where a stoppable prompt chunk keeps its state copy, and the layers per command buffer
#include <cstdint>
#include <vector>

#include "core/memory/chunk_backup.h"
#include "testing/test_support.h"

namespace {

using tona::backend::backup_plan;
using tona::backend::BackupPiece;
using tona::backend::stop_group;

uint64_t total(const std::vector<BackupPiece>& p) {
    uint64_t n = 0;
    for (const BackupPiece& x : p) n += x.bytes;
    return n;
}

// 2 KV buffers of 8 rows of 16 bytes, rows from 4 free: 2 x 4 x 16 = 128 bytes of room
void test_fits_exactly_and_splits_over_two_buffers() {
    const std::vector<BackupPiece> p = backup_plan({48, 80}, 2, 16, 4, 8);
    EXPECT(total(p) == 128);
    EXPECT(p.size() == 3);  // 48 into buffer 0, then 80 as 16 into buffer 0 and 64 into buffer 1
    EXPECT(p[0].ring == 0 && p[0].global == 0 && p[0].global_off == 64 && p[0].bytes == 48);
    EXPECT(p[1].ring == 1 && p[1].global == 0 && p[1].global_off == 112 && p[1].ring_off == 0 && p[1].bytes == 16);
    EXPECT(p[2].ring == 1 && p[2].global == 1 && p[2].global_off == 64 && p[2].ring_off == 16 && p[2].bytes == 64);
}

void test_one_byte_too_many_does_not_fit() {
    EXPECT(backup_plan({48, 84}, 2, 16, 4, 8).empty());
    EXPECT(backup_plan({16}, 2, 16, 8, 8).empty());  // no free row
    EXPECT(backup_plan({16}, 0, 16, 0, 8).empty());  // no KV buffer
    EXPECT(backup_plan({16}, 2, 0, 0, 8).empty());   // no row size
}

void test_every_piece_stays_inside_the_free_rows() {
    const std::vector<BackupPiece> p = backup_plan({20, 36, 4, 40}, 3, 12, 5, 9);
    EXPECT(total(p) == 100);
    for (const BackupPiece& x : p)
        EXPECT(x.global_off >= uint64_t{5} * 12 && x.global_off + x.bytes <= uint64_t{9} * 12 && x.global < 3);
}

void test_group_from_the_measured_time() {
    EXPECT(stop_group(0.0, 0.25, 6) == 1);   // not measured yet
    EXPECT(stop_group(0.15, 0.25, 6) == 1);  // Inkling 2 Mini at 2,048 tokens on an M1 Max
    EXPECT(stop_group(0.0625, 0.25, 6) == 4);
    EXPECT(stop_group(0.001, 0.25, 6) == 6);  // never more than the unstoppable grouping
    EXPECT(stop_group(2.0, 0.25, 6) == 1);    // never less than one
}

}  // namespace

int main() {
    return tona::test::run("chunk_backup", [] {
        test_fits_exactly_and_splits_over_two_buffers();
        test_one_byte_too_many_does_not_fit();
        test_every_piece_stays_inside_the_free_rows();
        test_group_from_the_measured_time();
    });
}
