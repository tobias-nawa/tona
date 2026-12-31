// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Stage 3 (#32) unit tests: unified KvPool accounting, TONA_PRIORITY policy (work / balanced / tona|speed),
// pressure shrink/expand/park decisions, and live /status kv_pool JSON telemetry.
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>

#include "core/memory/budget.h"
#include "core/memory/kv_pool.h"
#include "core/memory/priority.h"
#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using tona::backend::KvPool;
using tona::backend::KvPoolStats;
using tona::backend::PoolAction;
using tona::backend::PoolPressure;
using tona::backend::Priority;
using tona::backend::PriorityPolicy;

namespace {

struct EnvGuard {
    std::string key, old_val;
    bool had = false;
    EnvGuard(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) had = true, old_val = cur;
        if (v)
            tona::test::set_env(k, v);
        else
            tona::test::unset_env(k);
    }
    ~EnvGuard() {
        if (had)
            tona::test::set_env(key.c_str(), old_val.c_str());
        else
            tona::test::unset_env(key.c_str());
    }
};

void test_priority_parsing_and_policies() {
    using namespace tona::backend;
    EXPECT(priority_of("work") == Priority::Work);
    EXPECT(priority_of("balanced") == Priority::Balanced);
    EXPECT(priority_of("tona") == Priority::Tona);
    EXPECT(priority_of("speed") == Priority::Tona);
    EXPECT(priority_of("server") == Priority::Tona);
    EXPECT(priority_of("Tona") == Priority::Balanced);
    EXPECT(priority_of("unknown") == Priority::Balanced);
    EXPECT(priority_of("") == Priority::Balanced);

    EXPECT(std::string(priority_name(Priority::Work)) == "work");
    EXPECT(std::string(priority_name(Priority::Balanced)) == "balanced");
    EXPECT(std::string(priority_name(Priority::Tona)) == "tona");

    const PriorityPolicy pw = priority_policy(Priority::Work);
    const PriorityPolicy pb = priority_policy(Priority::Balanced);
    const PriorityPolicy pt = priority_policy(Priority::Tona);

    // Balanced preserves reference defaults bit for bit
    EXPECT(pb.vram_reserve_mb == 1024 && pb.ram_reserve_gb == 8.0 && pb.preempt_quantum_ms == 5000);
    EXPECT(pb.elastic_grow_calm_s == 30.0 && !pb.park_on_vram_pressure);
    // Work keeps more headroom, parks aggressively under pressure, waits longer to regrow
    EXPECT(pw.vram_reserve_mb > pb.vram_reserve_mb && pw.ram_reserve_gb > pb.ram_reserve_gb);
    EXPECT(pw.preempt_quantum_ms < pb.preempt_quantum_ms && pw.elastic_grow_calm_s > pb.elastic_grow_calm_s);
    EXPECT(pw.park_on_vram_pressure);
    // Tona/speed keeps maximum expert slots and longer preemption quantum
    EXPECT(pt.vram_reserve_mb < pb.vram_reserve_mb && pt.ram_reserve_gb < pb.ram_reserve_gb);
    EXPECT(pt.preempt_quantum_ms > pb.preempt_quantum_ms && pt.elastic_grow_calm_s < pb.elastic_grow_calm_s);
    EXPECT(!pt.park_on_vram_pressure);
}

void test_priority_env_overrides() {
    using namespace tona::backend;
    {
        EnvGuard g_p("TONA_PRIORITY", nullptr);
        EnvGuard g_r("TONA_VRAM_RESERVE_MB", nullptr);
        EnvGuard g_q("TONA_PREEMPT_QUANTUM_MS", nullptr);
        EXPECT(priority() == Priority::Balanced);
        EXPECT(effective_vram_reserve_mb(Priority::Balanced) == 1024);
        EXPECT(effective_preempt_quantum_ms(Priority::Balanced) == 5000);
    }
    {
        EnvGuard g_p("TONA_PRIORITY", "work");
        EnvGuard g_r("TONA_VRAM_RESERVE_MB", nullptr);
        EnvGuard g_q("TONA_PREEMPT_QUANTUM_MS", nullptr);
        EXPECT(priority() == Priority::Work);
        EXPECT(effective_vram_reserve_mb(Priority::Work) == 2048);
        EXPECT(effective_preempt_quantum_ms(Priority::Work) == 2000);
    }
    {
        EnvGuard g_p("TONA_PRIORITY", "speed");
        EnvGuard g_r("TONA_VRAM_RESERVE_MB", "1536");
        EnvGuard g_q("TONA_PREEMPT_QUANTUM_MS", "1234");
        EXPECT(priority() == Priority::Tona);
        EXPECT(effective_vram_reserve_mb(Priority::Tona) == 1536);
        EXPECT(effective_preempt_quantum_ms(Priority::Tona) == 1234);
    }
    {
        // The reserve of the KV split (plan_kv_split reads vram_reserve_bytes(priority())): it follows the priority
        EnvGuard g_p("TONA_PRIORITY", "work");
        EnvGuard g_r("TONA_VRAM_RESERVE_MB", nullptr);
        EXPECT(vram_reserve_bytes(priority()) == (2048ll << 20));
    }
    {
        EnvGuard g_p("TONA_PRIORITY", nullptr);
        EnvGuard g_r("TONA_VRAM_RESERVE_MB", nullptr);
        EXPECT(vram_reserve_bytes(priority()) == (1024ll << 20));  // the value before the change
    }
}

void test_kv_pool_accounting() {
    KvPool pool;
    pool.init(4, Priority::Balanced, 1024);
    EXPECT(pool.priority() == Priority::Balanced);
    EXPECT(pool.headroom_bytes() == (1024ull << 20));
    EXPECT(pool.slots_active() == 1 && pool.slots_cold() == 3);

    pool.set_slot_state(0, true, 46ull * 1000 * 1000, 274ull * 1000 * 1000);
    pool.set_slot_state(1, true, 92ull * 1000 * 1000, 548ull * 1000 * 1000);
    pool.set_slot_state(99, true, 1234, 5678);  // out-of-range ignored
    pool.set_slot_state(-1, true, 1234, 5678);
    pool.set_vram_reserved(69ull << 30);
    pool.set_elastic(3, 4);

    const KvPoolStats st = pool.snapshot(1);
    EXPECT(st.slots_total == 4 && st.slots_active == 2 && st.slots_cold == 2 && st.slots_parked == 1);
    EXPECT(std::fabs(st.vram_kv_mb() - 138.0) < 0.01);
    EXPECT(std::fabs(st.gtt_kv_mb() - 822.0) < 0.01);
    EXPECT(st.vram_reserved_bytes == (69ull << 30));
    EXPECT(st.elastic_live == 3 && st.elastic_total == 4);

    // Deactivating slot 1 zeroes its contribution immediately
    pool.set_slot_state(1, false, 92ull * 1000 * 1000, 548ull * 1000 * 1000);
    EXPECT(pool.slots_active() == 1 && pool.slots_cold() == 3);
    EXPECT(pool.vram_kv_bytes() == 46ull * 1000 * 1000);
    EXPECT(pool.gtt_kv_bytes() == 274ull * 1000 * 1000);
}

void test_kv_pool_pressure_and_growth_decisions() {
    const int64_t MiB = 1ll << 20;
    // Work mode: 2048 MiB headroom -> Short below 1024 MiB, Tight below 2048 MiB, Calm at/above 2048 MiB
    KvPool work;
    work.init(4, Priority::Work, 2048);
    EXPECT(work.classify_vram(3000 * MiB) == PoolPressure::Calm);
    EXPECT(work.classify_vram(1500 * MiB) == PoolPressure::Tight);
    EXPECT(work.classify_vram(800 * MiB) == PoolPressure::Short);

    // Calm: elastic growth passes through, no shrink or park
    const PoolAction a_calm = work.evaluate(3000 * MiB, +1, 2);
    EXPECT(a_calm.pressure == PoolPressure::Calm && a_calm.elastic_delta == 1 && !a_calm.shrink_idle_kv &&
           !a_calm.request_park);

    // Tight: suppresses elastic growth and requests idle KV shrink, does not park active streams yet
    const PoolAction a_tight = work.evaluate(1500 * MiB, +1, 1);
    EXPECT(a_tight.pressure == PoolPressure::Tight && a_tight.elastic_delta == 0 && a_tight.shrink_idle_kv &&
           !a_tight.request_park);

    // Short under Work: forwards shrink delta AND sets request_park = true
    const PoolAction a_short = work.evaluate(800 * MiB, -2, 0);
    EXPECT(a_short.pressure == PoolPressure::Short && a_short.elastic_delta == -2 && !a_short.shrink_idle_kv &&
           a_short.request_park);

    // Balanced under Short: does NOT force-park active streams
    KvPool bal;
    bal.init(4, Priority::Balanced, 1024);
    const PoolAction b_short = bal.evaluate(300 * MiB, -1, 1);
    EXPECT(b_short.pressure == PoolPressure::Short && b_short.shrink_idle_kv && !b_short.request_park);

    // Zero headroom is always Calm
    KvPool zero;
    zero.init(2, Priority::Tona, 0);
    EXPECT(zero.classify_vram(0) == PoolPressure::Calm);

    // VRAM needed for growth keeps free_vram - kv_delta >= headroom
    EXPECT(bal.vram_needed_for_growth(256 * MiB, 2000 * MiB) == 0);
    EXPECT(bal.vram_needed_for_growth(256 * MiB, 1100 * MiB) == static_cast<size_t>(180 * MiB));
}

void test_engine_status_exports_kv_pool() {
    EnvGuard g_p("TONA_PRIORITY", "work");
    EnvGuard g_r("TONA_VRAM_RESERVE_MB", nullptr);
    const tona::test::TempDir dir("kv-pool-status");
    const std::string path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    const auto model = tona::load_model(path);
    const tona::Tokenizer tok(model->gguf());
    const tona::server::ChatFormat& chat = tona::server::chat_format(model->chat_family());

    tona::test::preempt::PreemptBackend be(4, tona::test::lc::VOCAB, 128, false);
    tona::server::Generator gen(*model, be, nullptr, tok, chat);
    tona::server::Engine eng(gen, tok);

    const auto st = eng.status();
    EXPECT(st.contains("kv_pool") && st["kv_pool"].is_object());
    const auto& kp = st["kv_pool"];
    EXPECT(kp["slots_active"] == 1 && kp["slots_cold"] == 3 && kp["slots_parked"] == 0);
    EXPECT(kp["priority"] == "work" && kp["idle_parked"] == 0);
    EXPECT(kp["headroom_mb"].get<double>() > 2000.0);
    EXPECT(st.contains("vram_reserve") && st["vram_reserve"].is_object());
    const auto& vr = st["vram_reserve"];
    const size_t work_floor = 2048ull << 20;
    EXPECT(vr["floor_bytes"].get<size_t>() == work_floor);
    EXPECT(vr["effective_reserve_bytes"].get<size_t>() == work_floor);
    EXPECT(vr["observed_other_bytes"].get<size_t>() == 0);
    EXPECT(!vr["adaptive"].get<bool>());
}

// The policy's ram_reserve_gb (capped at 20 % of total RAM, min 2 GB) is the stash reserve
void test_stash_reserve_follows_policy() {
    EnvGuard g("TONA_TEST_STASH_RESERVE_GB", nullptr);
    using tona::backend::stash_reserve_gb_for;
    EXPECT(stash_reserve_gb_for(Priority::Balanced, 64.0) == 8.0);
    EXPECT(stash_reserve_gb_for(Priority::Work, 64.0) == 10.0);
    EXPECT(stash_reserve_gb_for(Priority::Tona, 64.0) == 6.0);
    EXPECT(stash_reserve_gb_for(Priority::Balanced, 32.0) == 6.4);
    EXPECT(stash_reserve_gb_for(Priority::Balanced, 16.0) == 3.2);
    EXPECT(tona::backend::stash_reserve_gb() == stash_reserve_gb_for(tona::backend::priority()));
    EnvGuard t("TONA_TEST_STASH_RESERVE_GB", "1.5");
    EXPECT(stash_reserve_gb_for(Priority::Work, 64.0) == 1.5);
}

// A park request parks one idle conversation (least recently used), never a slot a stream runs on
void test_park_request_parks_idle_only() {
    const tona::test::TempDir dir("kv-pool-park");
    const std::string path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    const auto model = tona::load_model(path);
    const tona::Tokenizer tok(model->gguf());
    const tona::server::ChatFormat& chat = tona::server::chat_format(model->chat_family());
    tona::test::preempt::PreemptBackend be(3, tona::test::lc::VOCAB, 128, false);
    tona::server::Generator gen(*model, be, nullptr, tok, chat);
    gen.select_slot({2, 3, 4, 5}, {0});  // idle conversation on slot 1 (slot 0 is busy)
    gen.prefill({2, 3, 4, 5});
    gen.select_slot({6, 7, 8, 9}, {0, 1});  // the running stream on slot 2
    gen.prefill({6, 7, 8, 9});
    auto st = gen.begin(8, [](int32_t) { return true; });
    EXPECT(st->slot == 2 && be.slot_active(1));

    EXPECT(!gen.park_idle_if_requested({2}));  // nothing requested
    be.park_request = true;
    EXPECT(gen.park_idle_if_requested({2}));
    EXPECT(!be.slot_active(1) && be.slot_active(2) && gen.idle_parks() == 1);
    be.park_request = true;
    EXPECT(!gen.park_idle_if_requested({2}));  // only the running stream is left: it is never parked
    EXPECT(be.slot_active(2) && be.deactivate_calls == 1 && gen.idle_parks() == 1);
    EXPECT(!be.park_request);  // a request is taken once
}

// A slot whose storage cannot be made is not available: the scheduler sees one slot less and the request waits for a
// free slot (SlotUnavailable) instead of failing; the slot is tried again when the server is idle
void test_slot_without_memory_is_not_available() {
    const tona::test::TempDir dir("kv-pool-nomem");
    const std::string path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    const auto model = tona::load_model(path);
    const tona::Tokenizer tok(model->gguf());
    const tona::server::ChatFormat& chat = tona::server::chat_format(model->chat_family());
    tona::test::preempt::PreemptBackend be(2, tona::test::lc::VOCAB, 128, false);
    tona::server::Generator gen(*model, be, nullptr, tok, chat);
    be.deactivate_slot(1);
    be.fail_activate = true;
    EXPECT(gen.seqs() == 2);
    bool waits = false;
    try {
        gen.select_slot({2, 3, 4, 5}, {0});  // slot 0 runs, slot 1 has no memory
    } catch (const tona::server::SlotUnavailable&) {
        waits = true;
    }
    EXPECT(waits && gen.seqs() == 1 && !be.slot_active(1));
    gen.select_slot({6, 7, 8, 9}, {});  // idle server: slot 0 serves, no error
    EXPECT(be.slot() == 0);
    be.fail_activate = false;  // memory is back: the idle server tries the slot again
    gen.select_slot({2, 3, 4, 5}, {0});
    EXPECT(gen.seqs() == 2 && be.slot() == 1 && be.slot_active(1));
}

void test_kv_pool_concurrent_access() {
    KvPool pool;
    pool.init(4, Priority::Balanced, 512);
    std::atomic<bool> stop{false};
    std::thread writer([&] {
        for (int i = 0; i < 200; i++) {
            pool.set_slot_state(i % 4, (i & 1) == 0, 1024ull * (i + 1), 512ull * i);
            pool.set_vram_reserved(4096ull * (i + 1));
            pool.set_elastic(i % 8, 8);
        }
        stop.store(true, std::memory_order_release);
    });
    while (!stop.load(std::memory_order_acquire)) {
        const KvPoolStats st = pool.snapshot(0);
        EXPECT(st.slots_total == 4 && st.slots_active >= 0 && st.slots_active <= 4);
        (void)pool.evaluate(256ll << 20, 1, 1);
        (void)pool.vram_needed_for_growth(64ull << 20, 256ll << 20);
    }
    writer.join();
}

void test_disk_scan_orphans_and_warm_cache() {
    const tona::test::TempDir dir("kv-pool-disk-cache");
    const std::string model_path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    const std::filesystem::path cache_dir = dir.path() / "cache";
    std::filesystem::create_directories(cache_dir);
    std::filesystem::permissions(cache_dir, std::filesystem::perms::owner_all, std::filesystem::perm_options::replace);
    std::ofstream(cache_dir / "stale.tmp") << "partial";
    std::ofstream(cache_dir / "stale.park") << "parked";
    std::ofstream(cache_dir / "keep.txt") << "note";

    EnvGuard g_cache("TONA_PROMPT_CACHE", cache_dir.string().c_str());
    const auto model = tona::load_model(model_path);
    const tona::Tokenizer tok(model->gguf());
    const tona::server::ChatFormat& chat = tona::server::chat_format(model->chat_family());
    std::vector<int32_t> long_prompt(1040, 2);
    long_prompt.back() = 3;
    bool can_stash = false;
    {
        tona::test::preempt::PreemptBackend be(2, tona::test::lc::VOCAB, 2048, false);
        tona::server::Generator gen(*model, be, nullptr, tok, chat);
        // No fingerprint prefix: not ours, so another model's files are left alone (own leftovers are swept, see
        // test_prompt_cache_recovery)
        EXPECT(std::filesystem::exists(cache_dir / "stale.tmp"));
        EXPECT(std::filesystem::exists(cache_dir / "stale.park"));
        EXPECT(std::filesystem::exists(cache_dir / "keep.txt"));
        can_stash = tona::backend::stash_fits(be.stash_bytes(), tona::backend::prompt_ram_gb(),
                                              tona::backend::free_ram_bytes(), 0);
        // First warm prefill writes to SSD; second hits has_or_pending()
        gen.prefill_warm(long_prompt, [] { return false; });
        gen.prefill_warm(long_prompt, [] { return false; });
        gen.flush_disk();
    }
    // Fresh Generator scans the written checkpoint and loads it via load_disk_checkpoint -> make_room()
    // On small CI runners (< 8 GB free RAM), store_warm() intentionally skips stashing to protect the 8 GB reserve.
    if (can_stash) {
        tona::test::preempt::PreemptBackend be2(2, tona::test::lc::VOCAB, 2048, false);
        tona::server::Generator gen2(*model, be2, nullptr, tok, chat);
        EXPECT(gen2.on_disk() >= 1);
        const auto info = gen2.prefill(long_prompt);
        EXPECT(info.reused >= 1024);
    }
}

}  // namespace

int main() {
    return tona::test::run("test_kv_pool", [] {
        test_priority_parsing_and_policies();
        test_priority_env_overrides();
        test_kv_pool_accounting();
        test_kv_pool_pressure_and_growth_decisions();
        test_engine_status_exports_kv_pool();
        test_stash_reserve_follows_policy();
        test_park_request_parks_idle_only();
        test_slot_without_memory_is_not_available();
        test_kv_pool_concurrent_access();
        test_disk_scan_orphans_and_warm_cache();
    });
}
