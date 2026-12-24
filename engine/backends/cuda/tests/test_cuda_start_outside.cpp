// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The stored outside bytes of a CUDA load (start_outside.h): store, read, a broken file, a missing folder and the
// bounds.
#include <filesystem>
#include <fstream>
#include <string>

#include "backends/cuda/start_outside.h"
#include "testing/test_support.h"

using namespace tona::cuda;

namespace {

constexpr uint64_t M = 1048576;

OutsideKey key(int seqs) {
    OutsideKey k;
    k.model_file = "m.gguf", k.model_bytes = 123, k.card = "sm120", k.card_total_mib = 16311, k.driver = 13000;
    k.engine = "v1", k.seqs = seqs;
    return k;
}

std::filesystem::path fresh_dir(const char* name) {
    const auto d = std::filesystem::temp_directory_path() / name;
    std::filesystem::remove_all(d);
    return d;
}

void test_store_and_read() {
    const auto dir = fresh_dir("tona-outside-a");
    EXPECT(outside_read(dir, key(1), 768 * M) == 0);  // nothing stored: the first start behaves as before
    EXPECT(outside_record(dir, key(1), 336 * M, 800 * M));
    EXPECT(outside_read(dir, key(1), 768 * M) == 336 * M);
    EXPECT(outside_read(dir, key(4), 768 * M) == 0);  // the number of conversations is part of the key
    EXPECT(outside_record(dir, key(1), 300 * M, 800 * M));
    EXPECT(outside_read(dir, key(1), 768 * M) == 300 * M);  // the smaller of the last two
    EXPECT(outside_record(dir, key(1), 500 * M, 800 * M));
    EXPECT(outside_read(dir, key(1), 768 * M) == 300 * M);  // 300 and 500: still the smaller
    EXPECT(outside_record(dir, key(1), 500 * M, 800 * M));
    EXPECT(outside_read(dir, key(1), 768 * M) == 500 * M);  // another program that loaded once is gone
}

// A first start while another program takes memory: the first value alone is used at the second start (too large: a
// few expert slots less, once), and the third start counts the smaller of the second and the first
void test_a_large_first_value_corrects_itself() {
    const auto dir = fresh_dir("tona-outside-e");
    EXPECT(outside_record(dir, key(1), 600 * M, 700 * M));  // first start, another program held 264 MiB
    EXPECT(outside_read(dir, key(1), 700 * M) == 600 * M);  // second start: only this value exists
    EXPECT(outside_record(dir, key(1), 336 * M, 700 * M));  // second start measured the true value
    EXPECT(outside_read(dir, key(1), 700 * M) == 336 * M);  // third start: the smaller of 336 and 600
}

void test_bounds() {
    const auto dir = fresh_dir("tona-outside-b");
    EXPECT(!outside_record(dir, key(1), 900 * M, 800 * M));  // implausible: not stored
    EXPECT(outside_read(dir, key(1), 768 * M) == 0);
    EXPECT(outside_record(dir, key(1), 700 * M, 800 * M));
    EXPECT(outside_read(dir, key(1), 600 * M) == 0);  // above the reserve at read: ignored
    EXPECT(outside_measured(15712 * M, 3196 * M, 12180 * M) == 336 * M);
    EXPECT(outside_measured(10 * M, 20 * M, 0) == 0);        // the card gained memory meanwhile
    EXPECT(outside_measured(100 * M, 50 * M, 80 * M) == 0);  // never negative
}

// The reserve of a load with a drafter holds the drafter's share, which is allocated by the end: the line compares with
// the reserve without it
void test_below_reserve_leaves_out_what_is_allocated() {
    EXPECT(outside_below_reserve(642 * M, 1712 * M, 944 * M) == 126 * M);  // Bolt: 768 base, ended at 642
    EXPECT(outside_below_reserve(650 * M, 1712 * M, 944 * M) == 118 * M);
    EXPECT(outside_below_reserve(770 * M, 768 * M, 0) == 0);        // Ornith at 770: not below
    EXPECT(outside_below_reserve(100 * M, 500 * M, 900 * M) == 0);  // the drafter share above the reserve: no line
}

void test_broken_and_missing() {
    const auto dir = fresh_dir("tona-outside-c");
    std::filesystem::create_directories(dir);
    {
        std::ofstream f(dir / "outside-vram.txt");
        f << "garbage without tabs\n" << key(1).text() << "\tabc\t1\n" << key(1).text() << "\t5\t\n";
    }
    EXPECT(outside_read(dir, key(1), 768 * M) == 0);  // broken lines are skipped, not a failure
    EXPECT(outside_record(dir, key(1), 7 * M, 800 * M));
    EXPECT(outside_read(dir, key(1), 768 * M) == 7 * M);
    EXPECT(outside_read({}, key(1), 768 * M) == 0);  // no folder
    EXPECT(!outside_record({}, key(1), 7 * M, 800 * M));
}

void test_entries_are_capped() {
    const auto dir = fresh_dir("tona-outside-d");
    for (int i = 1; i <= static_cast<int>(kOutsideMaxEntries) + 5; ++i) EXPECT(outside_record(dir, key(i), M, 800 * M));
    EXPECT(outside_load(dir).size() == kOutsideMaxEntries);
    EXPECT(outside_read(dir, key(1), 768 * M) == 0);  // the oldest are gone
}

}  // namespace

int main() {
    return tona::test::run("cuda_start_outside", [] {
        test_store_and_read();
        test_a_large_first_value_corrects_itself();
        test_bounds();
        test_below_reserve_leaves_out_what_is_allocated();
        test_broken_and_missing();
        test_entries_are_capped();
    });
}
