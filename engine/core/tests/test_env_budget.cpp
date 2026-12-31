// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// backend/env.h (typed TONA_* variables), backend/idx_share.h (TONA_IDX_SHARE) and backend/budget.h (RAM and VRAM
// limits). The limits are read once per process, so the program takes the scenario as its argument: `limited`
// (TONA_RAM_GB=20, TONA_VRAM_GB=9.5) or `unlimited`.
#ifdef _MSC_VER
#include <intrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "base/env.h"
#include "core/memory/budget.h"
#include "core/memory/priority.h"
#include "models/qwen4exp/idx_share.h"
#include "testing/test_support.h"

namespace {

constexpr const char* VAR = "TONA_TEST_VALUE";

void set(const char* v) {
    if (v)
        tona::test::set_env(VAR, v);
    else
        tona::test::unset_env(VAR);
}

void test_text_and_flag() {
    set(nullptr);
    EXPECT(tona::env::text(VAR) == nullptr && !tona::env::flag(VAR));
    set("");
    EXPECT(tona::env::text(VAR) == nullptr && !tona::env::flag(VAR));  // empty counts as unset
    set("abc");
    EXPECT(std::string(tona::env::text(VAR)) == "abc" && tona::env::flag(VAR));
    set("0");
    EXPECT(!tona::env::flag(VAR));
    set("1");
    EXPECT(tona::env::flag(VAR));
    set("false");
    EXPECT(tona::env::flag(VAR));  // only "0" switches off
}

void test_integer() {
    set(nullptr);
    EXPECT(tona::env::integer(VAR, 7) == 7);
    set("42");
    EXPECT(tona::env::integer(VAR, 7) == 42);
    set("-3");
    EXPECT(tona::env::integer(VAR, 7) == -3);
    set("9000000000");
    EXPECT(tona::env::integer(VAR, 7) == 9000000000LL);
    for (const char* bad : {"4x", "x4", "1.5", " 5", "0x10", "99999999999999999999"}) {
        set(bad);
        EXPECT(tona::env::integer(VAR, 7) == 7);  // never a silent 0
    }
}

void test_number() {
    set(nullptr);
    EXPECT(tona::env::number(VAR, 2.5) == 2.5);
    set("1.25");
    EXPECT(tona::env::number(VAR, 0) == 1.25);
    set("1e3");
    EXPECT(tona::env::number(VAR, 0) == 1000.0);
    set("-0.5");
    EXPECT(tona::env::number(VAR, 0) == -0.5);
    for (const char* bad : {"abc", "1.5x", "", "--1", " 1", "+1", "0x10"}) {  // what from_chars refuses, everywhere
        set(bad);
        EXPECT(tona::env::number(VAR, 9) == 9);
    }
    // read_double takes a prefix as from_chars does: "8.0 GT/s" ends after "8.0", "0x10" after the "0"
    double v = 0;
    const char* speed = "8.0 GT/s";
    EXPECT(tona::env::read_double(speed, speed + 8, v) == speed + 3 && v == 8.0);
    const char* hex = "0x10";
    EXPECT(tona::env::read_double(hex, hex + 4, v) == hex + 1 && v == 0.0);
    EXPECT(tona::env::read_double(speed, speed, v) == nullptr);
}

void test_idx_share() {
    const std::vector<bool> every_second{true, false, true, false, true, false, true, false, true, false, true, false};
    tona::test::unset_env("TONA_IDX_SHARE");
    EXPECT(tona::env::idx_full_layers(12) == every_second);
    tona::test::set_env("TONA_IDX_SHARE", "all");
    EXPECT(tona::env::idx_full_layers(12) == std::vector<bool>(12, true));
    tona::test::set_env("TONA_IDX_SHARE", "3,9");  // layer 0 is always full
    const std::vector<bool> listed{true, false, false, true, false, false, false, false, false, true, false, false};
    EXPECT(tona::env::idx_full_layers(12) == listed);
    tona::test::unset_env("TONA_IDX_SHARE");
}

// Since Linux 6.2 /proc/self/status sums the RSS counters from per-CPU batches (lib/percpu_counter.c: batch =
// max(32, 2 * CPUs) pages per CPU), so a reading can be off by CPUs * batch pages and a small process can read 0.
// The touched block is therefore a multiple of that worst case, and the first reading is only required to be sane.
long long rss_read_error_bytes() {
    const long long cpus = std::max(1u, std::thread::hardware_concurrency());
    return cpus * std::max(32LL, 2 * cpus) * 4096;
}

void test_ram_held() {
    const long long error = rss_read_error_bytes();
    const long long block = std::max(64LL << 20, 4 * error);
    const long long before = tona::backend::ram_held_bytes();
    EXPECT(before >= 0);
    std::vector<char> big(static_cast<size_t>(block), 1);  // touched, so the pages count
#ifdef _MSC_VER
    _ReadWriteBarrier();
    const volatile char* sink = big.data();
    (void)*sink;
#else
    asm volatile("" : : "r"(big.data()) : "memory");  // the compiler must not drop the allocation
#endif
    const long long after = tona::backend::ram_held_bytes();
#ifdef _MSC_VER
    _ReadWriteBarrier();
    (void)*sink;
#else
    asm volatile("" : : "r"(big.data()) : "memory");
#endif
    // Both readings can be off by the error in opposite directions: half the block still clears 2 * error.
    if (after < before + block / 2) std::fprintf(stderr, "ram_held: before %lld after %lld\n", before, after);
    EXPECT(after >= before + block / 2);
}

void test_limited() {
    EXPECT(tona::backend::ram_limit_gb() == 20.0 && tona::backend::vram_limit_gb() == 9.5);
    tona::test::unset_env("TONA_PROMPT_RAM_GB");
    // A quarter of the limit when plenty is left
    EXPECT(tona::backend::prompt_ram_gb() == 5.0);
    EXPECT(tona::backend::prompt_reserve_gb() == tona::backend::PROMPT_MIN_GB);
    tona::test::set_env("TONA_PROMPT_RAM_GB", "3.5");
    EXPECT(tona::backend::prompt_ram_gb() == 3.5 &&
           tona::backend::prompt_reserve_gb() == 3.5);  // the finer switch wins
    tona::test::set_env("TONA_PROMPT_RAM_GB", "0");
    EXPECT(tona::backend::prompt_ram_gb() == 0.0);
}

void test_unlimited() {
    EXPECT(tona::backend::ram_limit_gb() < 0 && tona::backend::vram_limit_gb() < 0);
    tona::test::unset_env("TONA_PROMPT_RAM_GB");
    const double expected_prompt = tona::backend::prompt_ram_gb_for(tona::backend::total_ram_bytes() / 1e9, -1.0, 0.0);
    EXPECT(tona::backend::prompt_ram_gb() == expected_prompt &&
           tona::backend::prompt_reserve_gb() == tona::backend::PROMPT_MIN_GB);
    EXPECT(tona::backend::env_gb("TONA_SURELY_UNSET") < 0);
}

void test_prompt_ram_formula() {
    using tona::backend::prompt_ram_gb_for;
    // Unset TONA_RAM_GB scales continuously at 20% of host RAM, clamped to [0.5, 12.0] GB.
    EXPECT(prompt_ram_gb_for(2.0, -1.0, 0.0) == 0.5);
    EXPECT(std::abs(prompt_ram_gb_for(8.0, -1.0, 0.0) - 1.6) < 1e-9);
    EXPECT(std::abs(prompt_ram_gb_for(16.0, -1.0, 0.0) - 3.2) < 1e-9);
    EXPECT(std::abs(prompt_ram_gb_for(32.0, -1.0, 0.0) - 6.4) < 1e-9);
    EXPECT(prompt_ram_gb_for(64.0, -1.0, 0.0) == 12.0);
    EXPECT(prompt_ram_gb_for(128.0, -1.0, 0.0) == 12.0);
    EXPECT(prompt_ram_gb_for(0.0, -1.0, 0.0) == 4.0);

    // Explicit TONA_RAM_GB returns 0.0 when remaining headroom is below PROMPT_MIN_GB (never exceeds tight limits).
    EXPECT(prompt_ram_gb_for(64.0, 20.0, 2.0) == 5.0);
    EXPECT(prompt_ram_gb_for(16.0, 8.0, 6.0) == 1.5);
    EXPECT(prompt_ram_gb_for(16.0, 8.0, 6.8) == 0.0);  // left = 0.7 < 1.0 -> 0.0
    EXPECT(prompt_ram_gb_for(8.0, 4.0, 4.0) == 0.0);   // left < 0 -> 0.0
    EXPECT(prompt_ram_gb_for(8.0, 1.2, 0.0) == 0.0);   // left = 0.7 < 1.0 -> 0.0
}

// TONA_PRIORITY: only "tona" gives the reserve's pass room away, and only without TONA_RAM_GB; unset and unknown
// text count as balanced
void test_priority(bool limited) {
    using tona::backend::Priority;
    tona::test::unset_env("TONA_PRIORITY");
    EXPECT(tona::backend::priority() == Priority::Balanced);
    tona::test::set_env("TONA_PRIORITY", "tona");
    EXPECT(tona::backend::priority() == Priority::Tona &&
           tona::backend::pass_room_gb(Priority::Tona) == (limited ? tona::backend::TIERED_CACHE_MIN_GB : 0.0));
    tona::test::set_env("TONA_PRIORITY", "work");
    EXPECT(tona::backend::priority() == Priority::Work &&
           tona::backend::pass_room_gb(Priority::Work) == tona::backend::TIERED_CACHE_MIN_GB);
    tona::test::set_env("TONA_PRIORITY", "Tona");  // the installer writes lower case; anything else keeps the memory
    EXPECT(tona::backend::priority() == Priority::Balanced &&
           tona::backend::pass_room_gb(Priority::Balanced) == tona::backend::TIERED_CACHE_MIN_GB);
    tona::test::unset_env("TONA_PRIORITY");
}

// Proportional RAM reserve: caps fixed 10/8/6 GB policy reserves at 20 % of total RAM (2 GB floor)
void test_proportional_ram_reserve() {
    using tona::backend::effective_ram_reserve_gb;
    using tona::backend::Priority;
    EXPECT(tona::backend::total_ram_bytes() > 0);
    // 8 GB: hits 2 GB floor for all policies
    EXPECT(effective_ram_reserve_gb(Priority::Work, 8.0) == 2.0);
    EXPECT(effective_ram_reserve_gb(Priority::Balanced, 8.0) == 2.0);
    EXPECT(effective_ram_reserve_gb(Priority::Tona, 8.0) == 2.0);
    // 16 GB: 0.20 * 16 = 3.2 GB caps all three policies
    EXPECT(effective_ram_reserve_gb(Priority::Work, 16.0) == 3.2);
    EXPECT(effective_ram_reserve_gb(Priority::Balanced, 16.0) == 3.2);
    EXPECT(effective_ram_reserve_gb(Priority::Tona, 16.0) == 3.2);
    // 32 GB: 0.20 * 32 = 6.4 GB caps Work/Balanced; Tona stays 6.0 GB
    EXPECT(effective_ram_reserve_gb(Priority::Work, 32.0) == 6.4);
    EXPECT(effective_ram_reserve_gb(Priority::Balanced, 32.0) == 6.4);
    EXPECT(effective_ram_reserve_gb(Priority::Tona, 32.0) == 6.0);
    // 60.5 GB / 64 GB: 0.20 * total >= 10, so Work 10 / Balanced 8 / Tona 6 GB are preserved identically
    EXPECT(effective_ram_reserve_gb(Priority::Work, 60.5) == 10.0);
    EXPECT(effective_ram_reserve_gb(Priority::Balanced, 60.5) == 8.0);
    EXPECT(effective_ram_reserve_gb(Priority::Tona, 60.5) == 6.0);
    EXPECT(effective_ram_reserve_gb(Priority::Work, 64.0) == 10.0);
    EXPECT(effective_ram_reserve_gb(Priority::Balanced, 0.0) == 8.0);
}

// The stash rule: it must fit the budget alone and the free RAM (plus what eviction frees), with the slack left over
void test_stash_fits() {
    constexpr double GB = 1e9;
    const double res = tona::backend::stash_reserve_gb();
    EXPECT(tona::backend::stash_fits(1 * GB, 12, 40 * GB, 0));
    EXPECT(!tona::backend::stash_fits(1, 0, 40 * GB, 0));           // TONA_PROMPT_RAM_GB=0: nothing is stashed
    EXPECT(!tona::backend::stash_fits(14.5 * GB, 12, 40 * GB, 0));  // larger than the budget, plenty of RAM
    EXPECT(!tona::backend::stash_fits(7 * GB, 12, (7 + res - 0.5) * GB, 0));      // reserve is missing
    EXPECT(tona::backend::stash_fits(7 * GB, 12, (7 + res - 0.5) * GB, 2 * GB));  // eviction makes room
    const double edge = 10 * GB;
    // Match stash_fits's own `bytes + reserve_gb * 1e9` evaluation order so non-integer host-RAM reserves cannot
    // round `(10 + res) * GB` 1 ULP below `edge + res * GB`.
    const double free_edge = edge + res * GB;
    EXPECT(tona::backend::stash_fits(edge, 12, free_edge, 0) && !tona::backend::stash_fits(edge + 1, 12, free_edge, 0));
}

// The server that hung for 48 min in the stash (512K, 2 slots, MemoryMax 54G on a 64 GB host): the numbers of the
// cgroup and the host before and after the copy of 7.6 GB. Neither state may allow it.
void test_hang_case() {
    namespace fs = std::filesystem;
    // One folder per process: ctest -j runs env_budget and env_budget_unlimited (the same binary) at the same time
    const fs::path dir = fs::temp_directory_path() / ("tona-test-hang-" + std::to_string(tona::test::pid()));
    fs::create_directories(dir);
    const double res64 = tona::backend::stash_reserve_gb_for(tona::backend::Priority::Balanced, 64.0);
    std::ofstream(dir / "memory.max") << "57982058496\n";
    std::ofstream(dir / "memory.stat") << "anon 2000000000\nfile 43171000320\nshmem 43170516992\nkernel 214003712\n";
    const double before = tona::backend::cgroup_headroom_bytes(dir.string());  // 12.6 GB; host MemAvailable then ~12.7
    EXPECT(before > 12.5e9 && before < 12.7e9);
    EXPECT(!tona::backend::stash_fits(7.6e9, 12, std::min(before, 12.7e9), 0, res64));
    std::ofstream(dir / "memory.stat") << "anon 9502650368\nfile 43171000320\nshmem 43170516992\nkernel 214003712\n";
    const double after = tona::backend::cgroup_headroom_bytes(dir.string());  // 5.1 GB
    EXPECT(after > 5.0e9 && after < 5.2e9);
    EXPECT(!tona::backend::stash_fits(7.6e9, 12, std::min(after, 5.0e9), 0, res64));
    fs::remove_all(dir);
}

void test_stat_and_cgroup() {
    EXPECT(tona::backend::stat_value("a 1\nanon 7\nxanon 9\n", "anon") == 7);  // whole key, at the start of a line
    EXPECT(tona::backend::stat_value("a 1\n", "anon") == -1);
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("tona-test-cgroup-" + std::to_string(tona::test::pid()));
    fs::create_directories(dir);
    std::ofstream(dir / "memory.max") << "1000000\n";
    std::ofstream(dir / "memory.stat") << "anon 300000\nfile 900000\nshmem 100000\nkernel 50000\n";
    EXPECT(tona::backend::cgroup_headroom_bytes(dir.string()) == 1000000 - 450000);  // page cache does not count
    std::ofstream(dir / "memory.max") << "max\n";
    EXPECT(tona::backend::cgroup_headroom_bytes(dir.string()) < 0);
    fs::remove_all(dir);
    EXPECT(tona::backend::cgroup_headroom_bytes("/nonexistent") < 0);
    EXPECT(tona::backend::free_ram_bytes() > 0);
}

// The four cases of the RAM cap: no limit, the setting only, a cgroup only, both (different either way), and the
// cgroups of a nested path: the smallest memory.max of the chain counts; a v1 hierarchy and "max" are no limit
void test_ram_cap_cases() {
    namespace fs = std::filesystem;
    using tona::backend::cgroup_limit_bytes;
    using tona::backend::ram_cap_gb_of;
    const fs::path root = fs::temp_directory_path() / ("tona-test-cap-" + std::to_string(tona::test::pid()));
    fs::create_directories(root / "a" / "b" / "c");
    std::ofstream(root / "a" / "memory.max") << "32000000000\n";
    std::ofstream(root / "a" / "b" / "memory.max") << "max\n";
    std::ofstream(root / "a" / "b" / "c" / "memory.max") << "50000000000\n";  // a leaf above the limit of its parent
    const std::string nested = "0::/a/b/c\n";
    EXPECT(cgroup_limit_bytes(root.string(), nested) == 32e9);  // the smallest of the chain
    EXPECT(cgroup_limit_bytes(root.string(), "0::/a/b\n") == 32e9);
    EXPECT(cgroup_limit_bytes(root.string(), "0::/\n") < 0);                     // the root: no limit
    EXPECT(cgroup_limit_bytes(root.string(), "0::malformed\n") < 0);             // missing slash: must not throw
    EXPECT(cgroup_limit_bytes(root.string(), "12:memory:/a\n11:cpu:/a\n") < 0);  // v1: not read
    EXPECT(cgroup_limit_bytes(root.string(), "") < 0);
    fs::remove_all(root);
    EXPECT(ram_cap_gb_of(-1, -1) < 0 &&
           ram_cap_gb_of(-1, 32e9) < 0);    // no limit; a cgroup only: no cap (free RAM shows it)
    EXPECT(ram_cap_gb_of(40, -1) == 40);    // the setting only
    EXPECT(ram_cap_gb_of(40, 32e9) == 32);  // the cgroup is smaller: the kernel kills at 32
    EXPECT(ram_cap_gb_of(20, 32e9) == 20);  // the setting is smaller
    EXPECT(ram_cap_gb_of(19, 19e9) == 19);  // the installed service: MemoryMax = setting
}

}  // namespace

int main(int argc, char** argv) {
    const bool limited = argc > 1 && std::strcmp(argv[1], "limited") == 0;
    return tona::test::run("test_env_budget", [limited] {
        tona::test::unset_env("TONA_RAM_GB"), tona::test::unset_env("TONA_VRAM_GB");
        if (limited) tona::test::set_env("TONA_RAM_GB", "20"), tona::test::set_env("TONA_VRAM_GB", "9.5");
        test_text_and_flag();
        test_integer();
        test_number();
        test_idx_share();
        test_ram_held();
        test_proportional_ram_reserve();
        test_prompt_ram_formula();
        test_stash_fits();
        test_priority(limited);
        test_hang_case();
        test_stat_and_cgroup();
        test_ram_cap_cases();
        limited ? test_limited() : test_unlimited();
    });
}
