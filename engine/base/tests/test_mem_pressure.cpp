// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for OS memory-pressure parsing, classification, hysteresis tracker, and live monitor.
#include <cstring>

#include "base/mem_pressure.h"
#include "testing/test_support.h"

using namespace tona::mem_pressure;

namespace {

void test_parse_psi_memory() {
    const PsiMemory ok = parse_psi_memory(
        "some avg10=24.50 avg60=12.00 avg300=3.10 total=987654\n"
        "full avg10=11.25 avg60=4.00 avg300=1.00 total=123456\n");
    EXPECT(ok.valid);
    EXPECT(ok.some_avg10 > 24.49 && ok.some_avg10 < 24.51);
    EXPECT(ok.full_avg10 > 11.24 && ok.full_avg10 < 11.26);

    const PsiMemory some_only = parse_psi_memory("some avg10=0.00 avg60=0.00 avg300=0.00 total=0");
    EXPECT(some_only.valid && some_only.some_avg10 == 0.0 && some_only.full_avg10 == 0.0);

    const PsiMemory empty = parse_psi_memory("");
    EXPECT(!empty.valid);

    const PsiMemory malformed = parse_psi_memory("some avg10=notanumber avg60=0\nfull noavg\n");
    EXPECT(!malformed.valid);
}

void test_evaluate_level() {
    const PsiMemory calm{0.0, 0.0, true};
    const PsiMemory inv{99.0, 99.0, false};
    constexpr double kReserve = 8.0e9;

    // Normal: plenty of free RAM, low PSI, no OS notifications
    EXPECT(evaluate_level(calm, 10.0e9, kReserve, false, false) == Level::Normal);
    EXPECT(evaluate_level(inv, 10.0e9, kReserve, false, false) == Level::Normal);
    // Boundary values stay Normal (strict > / < checks)
    EXPECT(evaluate_level({20.0, 10.0, true}, 4.0e9, kReserve, false, false) == Level::Normal);
    // Unknown reserve (<= 0) or unknown free (< 0) skips free-RAM comparison
    EXPECT(evaluate_level(calm, 0.0, 0.0, false, false) == Level::Normal);
    EXPECT(evaluate_level(calm, -1.0, kReserve, false, false) == Level::Normal);

    // Tight triggers: PSI some > 20, OS warn, or free < 50% of reserve
    EXPECT(evaluate_level({20.1, 0.0, true}, 10.0e9, kReserve, false, false) == Level::Tight);
    EXPECT(evaluate_level(calm, 10.0e9, kReserve, true, false) == Level::Tight);
    EXPECT(evaluate_level(calm, 3.9e9, kReserve, false, false) == Level::Tight);

    // Critical triggers: PSI some > 50, PSI full > 10, OS critical, or free < 25% of reserve
    EXPECT(evaluate_level({50.1, 0.0, true}, 10.0e9, kReserve, false, false) == Level::Critical);
    EXPECT(evaluate_level({5.0, 10.1, true}, 10.0e9, kReserve, false, false) == Level::Critical);
    EXPECT(evaluate_level(calm, 10.0e9, kReserve, false, true) == Level::Critical);
    EXPECT(evaluate_level(calm, 1.9e9, kReserve, false, false) == Level::Critical);

    EXPECT(std::strcmp(level_name(Level::Normal), "normal") == 0);
    EXPECT(std::strcmp(level_name(Level::Tight), "tight") == 0);
    EXPECT(std::strcmp(level_name(Level::Critical), "critical") == 0);
}

void test_hook_enabled_policy() {
    EXPECT(hook_enabled(nullptr, false));
    EXPECT(!hook_enabled(nullptr, true));
    EXPECT(hook_enabled("", false));
    EXPECT(!hook_enabled("", true));
    EXPECT(!hook_enabled("0", false));
    EXPECT(!hook_enabled("0", true));
    EXPECT(hook_enabled("1", false));
    EXPECT(hook_enabled("1", true));
}

void test_tracker_tight_and_busy() {
    // Disabled tracker emits nothing
    Tracker off({3, false});
    for (int i = 0; i < 5; ++i) {
        const Action a = off.update(Level::Critical, true, true);
        EXPECT(!a.evict_stash);
        EXPECT(!a.request_unload);
    }

    Tracker tr({3, true});
    // Tight evicts stash immediately when present, never increments critical streak
    Action a = tr.update(Level::Tight, true, true);
    EXPECT(a.evict_stash);
    EXPECT(!a.request_unload);
    EXPECT(tr.critical_streak() == 0);
    a = tr.update(Level::Tight, true, false);
    EXPECT(!a.evict_stash);
    EXPECT(!a.request_unload);

    // Critical while busy evicts stash but never triggers unload
    for (int i = 0; i < 4; ++i) {
        a = tr.update(Level::Critical, false, i == 0);
        EXPECT(a.evict_stash == (i == 0));
        EXPECT(!a.request_unload);
        EXPECT(tr.critical_streak() == 0);
    }
}

void test_tracker_critical_unload() {
    Tracker tr({3, true});
    // Critical while idle builds streak; a drop to Tight resets streak before threshold
    EXPECT(!tr.update(Level::Critical, true, false).request_unload);
    EXPECT(tr.critical_streak() == 1);
    EXPECT(!tr.update(Level::Critical, true, false).request_unload);
    EXPECT(tr.critical_streak() == 2);
    EXPECT(!tr.update(Level::Tight, true, false).request_unload);
    EXPECT(tr.critical_streak() == 0);

    // Three consecutive Critical idle ticks fire unload exactly once
    EXPECT(!tr.update(Level::Critical, true, false).request_unload);
    EXPECT(!tr.update(Level::Critical, true, false).request_unload);
    Action a = tr.update(Level::Critical, true, true);
    EXPECT(a.evict_stash);
    EXPECT(a.request_unload);
    EXPECT(tr.unload_requested());
    // Tick 4 does not re-fire unload
    a = tr.update(Level::Critical, true, false);
    EXPECT(!a.request_unload);
    EXPECT(tr.unload_requested());

    // Normal resets streak and unload_requested; reset_idle does the same
    EXPECT(!tr.update(Level::Normal, true, true).evict_stash);
    EXPECT(tr.critical_streak() == 0);
    EXPECT(!tr.unload_requested());
    EXPECT(!tr.update(Level::Critical, true, false).request_unload);
    EXPECT(tr.critical_streak() == 1);
    tr.reset_idle();
    EXPECT(tr.critical_streak() == 0);
    EXPECT(!tr.unload_requested());
}

// An idle unload has to give back what is missing; a reserve of 8 GB makes 2 GB the critical threshold (25 %)
void test_unload_helps() {
    constexpr double GB = 1.0e9, reserve = 8 * GB;
    // A card with everything resident: nothing pinned, 0 GB freed, 1.5 GB free of the 2 GB threshold: the old rule
    // (always unload) paid a reload for nothing
    EXPECT(unload_needed_bytes(1.5 * GB, reserve) > 0.49 * GB && unload_needed_bytes(1.5 * GB, reserve) < 0.51 * GB);
    EXPECT(!unload_helps(0.0, 1.5 * GB, reserve));
    // A card with 30 GB of pinned experts: the unload frees more than is missing
    EXPECT(unload_helps(30 * GB, 1.5 * GB, reserve));
    // Pinned buffers smaller than the shortage do not help
    EXPECT(!unload_helps(0.3 * GB, 1.5 * GB, reserve));
    // Unified memory (Mac): the heap buffers are freed
    EXPECT(unload_helps(20 * GB, 0.2 * GB, reserve));
    // Critical by PSI or an OS notice while the free RAM lies above the threshold: the threshold itself is the shortage
    EXPECT(unload_needed_bytes(6 * GB, reserve) == 2 * GB);
    EXPECT(!unload_helps(1.0 * GB, 6 * GB, reserve));
    EXPECT(unload_helps(2.0 * GB, 6 * GB, reserve));
    // No reserve known: no basis to refuse
    EXPECT(unload_helps(0.0, 1.0 * GB, 0.0));
}

void test_live_monitor_smoke() {
    OsMonitor mon;
    // Extremely low free RAM relative to reserve must classify as Critical on every OS
    const Sample crit = mon.sample(1.0e6, 8.0e9);
    EXPECT(crit.level == Level::Critical);
    // Ample free RAM relative to tiny reserve must not fail or crash
    const Sample ok = mon.sample(64.0e9, 1.0e6);
    EXPECT(ok.free_bytes == 64.0e9 && ok.reserve_bytes == 1.0e6);
}

}  // namespace

int main() {
    return tona::test::run("test_mem_pressure", [] {
        test_parse_psi_memory();
        test_evaluate_level();
        test_hook_enabled_policy();
        test_tracker_tight_and_busy();
        test_tracker_critical_unload();
        test_unload_helps();
        test_live_monitor_smoke();
    });
}
