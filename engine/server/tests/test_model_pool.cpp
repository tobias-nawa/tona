// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for ModelPool multi-model routing, exclusive GPU hot-swap serialization, model catalog loading/scanning,
// request "model" parsing, and the vision encoder registry hook.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "core/registry.h"
#include "media/image/image_encoder.h"
#include "server/api.h"
#include "server/model_pool.h"
#include "testing/test_support.h"

using namespace tona::server;
namespace fs = std::filesystem;

namespace {

struct Gate {
    std::mutex mu;
    std::condition_variable cv;
    bool entered = false;
    bool open = false;

    void enter_and_wait() {
        std::unique_lock lk(mu);
        entered = true;
        cv.notify_all();
        cv.wait(lk, [&] { return open; });
    }
    void wait_entered() {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return entered; });
    }
    void release() {
        {
            std::lock_guard lk(mu);
            open = true;
        }
        cv.notify_all();
    }
};

void test_single_slot_pool() {
    ModelPool pool;
    EXPECT(pool.size() == 1);
    EXPECT(pool.active() == pool.resolve(""));
    EXPECT(pool.active() == pool.resolve("default"));
    // Single-model server falls back to default for arbitrary client model names (e.g. Claude Code)
    EXPECT(pool.active() == pool.resolve("claude-sonnet-4"));

    pool.set_default_identity("tona-coder", "Tona Coder");
    EXPECT(pool.active()->id == "tona-coder");
    EXPECT(pool.active()->display_name == "Tona Coder");
    EXPECT(pool.active() == pool.resolve("tona-coder"));

    LifecycleConfig cfg;
    cfg.lazy_load = true;
    pool.active()->lifecycle = std::make_unique<ModelLifecycle>(cfg, [] {}, [] {});
    EXPECT(pool.active()->lifecycle->load_now().empty());
    const auto wait = pool_idle_exit_wait(pool, std::chrono::milliseconds(50), ModelLifecycle::Clock::now());
    EXPECT(wait.has_value() && wait->count() > 0);
}

void test_multi_slot_routing_and_claude_alias() {
    ModelPool pool;
    pool.set_default_identity("coder-iq1_m", "Coder");
    pool.add_alias(*pool.active(), "qwen3.8-flash-next-coder");
    ModelSlot& second = pool.add("ornith-1.5-35b-a3b");
    pool.set_slot_identity(second, "ornith-1.5-35b", "Ornith 1.5");
    EXPECT(pool.size() == 2);
    EXPECT(pool.resolve("") == pool.active());
    EXPECT(pool.resolve("default") == pool.active());
    EXPECT(pool.resolve("coder-iq1_m") == pool.active());
    EXPECT(pool.resolve("qwen3.8-flash-next-coder") == pool.active());
    EXPECT(pool.resolve("ornith-1.5-35b-a3b").get() == &second);
    EXPECT(pool.resolve("ornith-1.5-35b").get() == &second);
    // Claude Code subagent aliases fall back cleanly to the active slot even in multi-slot mode
    EXPECT(pool.resolve("claude-sonnet-4-5") == pool.active());
    EXPECT(pool.resolve("claude-haiku-4-5") == pool.active());
    EXPECT(pool.find("claude-sonnet-4-5") == nullptr);
    // Unknown non-claude model IDs still return nullptr (404)
    EXPECT(pool.resolve("nonexistent") == nullptr);
    // Adding an existing ID returns the same slot and can promote it to default
    EXPECT(&pool.add("ornith-1.5-35b-a3b", true) == &second);
    EXPECT(pool.active().get() == &second);
    EXPECT(pool.is_active(second));
    EXPECT(pool.resolve("claude-sonnet-4-5").get() == &second);
    EXPECT(pool.all().size() == 2);

    const ModelPool& cpool = pool;
    EXPECT(cpool.active().get() == &second);
    EXPECT(cpool.resolve("ornith-1.5-35b-a3b").get() == &second);
    EXPECT(cpool.resolve("nonexistent") == nullptr);
    EXPECT(cpool.find("ornith-1.5-35b-a3b").get() == &second);
    EXPECT(cpool.find("nonexistent") == nullptr);
    const SlotIdentity id = cpool.identity_of(second);
    EXPECT(id.id == "ornith-1.5-35b-a3b" && id.display_name == "Ornith 1.5");

    second.vision_encoder = true;
    second.reset_runtime();
    EXPECT(!second.vision_encoder && second.model == nullptr);
}

void test_exclusive_swap_drains_before_loading() {
    ModelPool pool;
    pool.set_default_identity("model-a", "Model A");
    ModelSlot& a = *pool.active();
    ModelSlot& b = pool.add("model-b");

    std::mutex ev_mu;
    std::vector<std::string> events;
    std::atomic<int> loaded_now{0}, max_loaded{0}, exits{0};
    auto record = [&](const std::string& e) {
        std::lock_guard lk(ev_mu);
        events.push_back(e);
    };
    auto on_load = [&](const std::string& name) {
        const int cur = loaded_now.fetch_add(1) + 1;
        int prev = max_loaded.load();
        while (cur > prev && !max_loaded.compare_exchange_weak(prev, cur)) {
        }
        record("load:" + name);
    };
    auto on_unload = [&](const std::string& name) {
        loaded_now.fetch_sub(1);
        record("unload:" + name);
    };

    LifecycleConfig cfg;
    cfg.lazy_load = true;
    cfg.idle_exit = std::chrono::milliseconds(0);  // swap eviction must NOT trigger idle exit
    a.lifecycle =
        std::make_unique<ModelLifecycle>(cfg, [&] { on_load("a"); }, [&] { on_unload("a"); }, [&] { exits++; });
    b.lifecycle =
        std::make_unique<ModelLifecycle>(cfg, [&] { on_load("b"); }, [&] { on_unload("b"); }, [&] { exits++; });

    // Load A and hold an active request lease on A
    auto lease_a = pool.acquire_lease(a);
    EXPECT(static_cast<bool>(lease_a) && a.lifecycle->state() == ModelState::Loaded);

    // Concurrently request B: must wait until lease_a drops, unload A, then load B
    std::atomic<bool> b_got{false};
    std::thread req_b([&] {
        auto res = pool.acquire_lease(b);
        b_got = static_cast<bool>(res);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    EXPECT(!b_got && a.lifecycle->state() == ModelState::Loaded && b.lifecycle->state() == ModelState::Unloaded);

    // Release lease on A -> swap completes
    lease_a.lease.release();
    req_b.join();

    EXPECT(b_got && a.lifecycle->state() == ModelState::Unloaded && b.lifecycle->state() == ModelState::Loaded);
    EXPECT(pool.active().get() == &b);
    EXPECT(max_loaded.load() == 1);  // never two models in VRAM simultaneously
    EXPECT(exits.load() == 0);       // swap eviction never triggers idle-exit
    EXPECT((events == std::vector<std::string>{"load:a", "unload:a", "load:b"}));

    // switch_to back to A drains B and loads A cleanly
    const SwitchResult sw = pool.switch_to("model-a");
    EXPECT(sw.found && sw.ok && sw.slot.get() == &a && pool.active().get() == &a);
    EXPECT(a.lifecycle->state() == ModelState::Loaded && b.lifecycle->state() == ModelState::Unloaded);
    EXPECT(max_loaded.load() == 1);
    EXPECT(!pool.switch_to("missing").found);
    pool.shutdown_all();
}

void test_concurrent_requests_serialize_swap() {
    ModelPool pool;
    pool.set_default_identity("model-a", "Model A");
    ModelSlot& a = *pool.active();
    ModelSlot& b = pool.add("model-b");

    Gate load_b_gate;
    std::atomic<int> loads_a{0}, unloads_a{0}, loads_b{0}, loaded_now{0}, max_loaded{0}, ok{0};
    auto track_load = [&](std::atomic<int>& counter) {
        const int cur = loaded_now.fetch_add(1) + 1;
        int prev = max_loaded.load();
        while (cur > prev && !max_loaded.compare_exchange_weak(prev, cur)) {
        }
        counter++;
    };
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    a.lifecycle = std::make_unique<ModelLifecycle>(
        cfg, [&] { track_load(loads_a); },
        [&] {
            loaded_now.fetch_sub(1);
            unloads_a++;
        });
    b.lifecycle = std::make_unique<ModelLifecycle>(
        cfg,
        [&] {
            track_load(loads_b);
            load_b_gate.enter_and_wait();
        },
        [&] { loaded_now.fetch_sub(1); });

    EXPECT(a.lifecycle->load_now().empty());
    constexpr int kThreads = 6;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int i = 0; i < kThreads; i++) {
        threads.emplace_back([&] {
            auto res = pool.acquire_lease(b);
            if (res) ok++;
        });
    }
    load_b_gate.wait_entered();
    EXPECT(a.lifecycle->state() == ModelState::Unloaded);
    load_b_gate.release();
    for (auto& t : threads) t.join();

    EXPECT(ok == kThreads && loads_a == 1 && unloads_a == 1 && loads_b == 1 && max_loaded == 1);
    pool.shutdown_all();
}

void test_model_catalog_file_and_dir_scan() {
    tona::test::TempDir dir("model_catalog");
    const fs::path models = dir.path() / "models";
    fs::create_directories(models / "coder-iq1_m");
    fs::create_directories(models / "ornith-1.5-35b-a3b");
    fs::create_directories(models / "mtp-q8_0");
    fs::create_directories(models / "coder-iq1_m-mmproj");
    fs::create_directories(models / ".hidden");

    const fs::path coder1 = models / "coder-iq1_m" / "Coder-00001-of-00002.gguf";
    const fs::path coder2 = models / "coder-iq1_m" / "Coder-00002-of-00002.gguf";
    const fs::path mmproj = models / "coder-iq1_m" / "mmproj-coder.gguf";
    const fs::path ornith = models / "ornith-1.5-35b-a3b" / "Ornith.gguf";
    std::ofstream(coder1) << "x";
    std::ofstream(coder2) << "y";
    std::ofstream(mmproj) << "m";
    std::ofstream(ornith) << "o";
    std::ofstream(models / "mtp-q8_0" / "mtp.gguf") << "d";
    std::ofstream(models / "coder-iq1_m-mmproj" / "mmproj.gguf") << "v";

    // Directory scan picks shard-1, skips mmproj, drafter dirs, and hidden dirs
    const auto scanned = scan_models_dir(models.string());
    EXPECT(scanned.size() == 2);
    EXPECT(scanned[0].id == "coder-iq1_m" && scanned[0].spec.model_path == coder1.string());
    EXPECT(scanned[1].id == "ornith-1.5-35b-a3b" && scanned[1].spec.model_path == ornith.string());

    // JSON catalog file loads existing entries and skips missing files
    const fs::path cat_path = dir.path() / "catalog.json";
    const json doc = {{"models",
                       {{{"id", "coder-iq1_m"},
                         {"display_name", "Coder IQ1_M"},
                         {"task", "coding"},
                         {"model_path", coder1.string()},
                         {"drafter_flag", "--mtp"},
                         {"drafter_path", (models / "mtp-q8_0" / "mtp.gguf").string()},
                         {"n_ctx", 262144}},
                        {{"id", "ornith-1.5-35b-a3b"},
                         {"display_name", "Ornith 1.5"},
                         {"tasks", json::array({"knowledge", "coding"})},
                         {"model_path", ornith.string()},
                         {"n_ctx", 131072}},
                        {{"id", "missing-model"}, {"model_path", (models / "missing.gguf").string()}}}}};
    std::ofstream(cat_path) << doc.dump();
    std::string cat_err;
    const auto loaded = load_model_catalog_file(cat_path.string(), &cat_err);
    EXPECT(cat_err.empty() && loaded.size() == 2 && loaded[0].spec.drafter_flag == "--mtp" &&
           loaded[1].spec.n_ctx == 131072);
    EXPECT(loaded[0].task == "coding" && loaded[1].task == "knowledge");
    // Explicit version 1 succeeds; unsupported or non-integer versions fail with a clear error
    json v1 = doc;
    v1["version"] = 1;
    std::ofstream(cat_path) << v1.dump();
    EXPECT(load_model_catalog_file(cat_path.string(), &cat_err).size() == 2 && cat_err.empty());
    for (const json& bad : {json(2), json(0), json("1")}) {
        json bv = doc;
        bv["version"] = bad;
        std::ofstream(cat_path) << bv.dump();
        EXPECT(load_model_catalog_file(cat_path.string(), &cat_err).empty() && !cat_err.empty());
    }

    // register_catalog_entries renames the default slot matching primary_path and adds secondary slots lazily
    ModelPool pool;
    int new_slots = 0;
    const size_t added = register_catalog_entries(pool, loaded, coder1.string(), [&](ModelSlot&) { new_slots++; });
    EXPECT(added == 1 && new_slots == 1 && pool.size() == 2);
    EXPECT(pool.active()->id == "coder-iq1_m" && pool.active()->display_name == "Coder IQ1_M");
    EXPECT(pool.find("ornith-1.5-35b-a3b") != nullptr);
    // Re-running refresh is idempotent
    EXPECT(register_catalog_entries(pool, loaded, coder1.string(), [&](ModelSlot&) { new_slots++; }) == 0);
    EXPECT(new_slots == 1);
}

void test_request_model_field() {
    const json oai = {{"model", "ornith"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}};
    EXPECT(from_openai(oai, false).model == "ornith");
    const json ant = {{"model", "coder"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}};
    EXPECT(from_anthropic(ant, false).model == "coder");
}

void test_encoder_registry_hook() {
    namespace reg = tona::backend::registry;
    auto null_enc = [](const tona::vision::Mmproj&, bool) { return std::shared_ptr<tona::vision::ImageEncoder>{}; };
    EXPECT(!reg::has_vision("pool-vision"));
    reg::add_vision({"pool-vision", {}, null_enc, true});
    EXPECT(reg::has_vision("pool-vision") && reg::has_vision("auto"));
    reg::remove_vision("pool-vision");
    EXPECT(!reg::has_vision("pool-vision"));
}

void run_stress_worker(ModelPool& pool, const std::atomic<bool>& stop, int tid) {
    int step = 0;
    while (!stop.load(std::memory_order_acquire)) {
        const std::string name = (step++ % 3 == 0) ? "anchor" : ("dyn-" + std::to_string((tid + step) % 4));
        if (auto slot = pool.resolve(name)) {
            auto lease = pool.acquire_lease(slot, true);
            (void)pool.identity_of(*slot);
            if (lease) std::this_thread::yield();
        }
        for (const auto& s : pool.all()) (void)pool.identity_of(*s);
        (void)pool.switch_to(name, true);
    }
}

void run_stress_round(ModelPool& pool, const LifecycleConfig& cfg) {
    for (int k = 0; k < 4; ++k)
        pool.add("dyn-" + std::to_string(k)).lifecycle = std::make_unique<ModelLifecycle>(cfg, [] {}, [] {});
    std::atomic<bool> stop{false};
    std::vector<std::thread> workers;
    workers.emplace_back([&] {
        for (int k = 0; k < 4; ++k) {
            std::this_thread::yield();
            (void)pool.remove("dyn-" + std::to_string(k));
        }
        stop.store(true, std::memory_order_release);
    });
    for (int t = 0; t < 4; ++t) workers.emplace_back([&, t] { run_stress_worker(pool, stop, t); });
    for (auto& th : workers) th.join();
}

void test_concurrent_remove_switch_lease_stress() {
    ModelPool pool;
    pool.set_default_identity("anchor", "Anchor");
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    pool.active()->lifecycle = std::make_unique<ModelLifecycle>(cfg, [] {}, [] {});
    for (int round = 0; round < 12; ++round) run_stress_round(pool, cfg);
    EXPECT(pool.size() == 1 && pool.active() != nullptr);
    pool.shutdown_all();
}

void test_catalog_publish_atomicity_and_load_active_and_coresident() {
    // CORE-P0-4: concurrent register_catalog_entries never publishes half-initialized slots or invokes on_new_slot
    // twice.
    tona::test::TempDir dir("atomic_cat");
    std::vector<ModelCatalogEntry> entries;
    for (int i = 0; i < 6; ++i) {
        const fs::path p = dir.path() / ("m" + std::to_string(i) + ".gguf");
        std::ofstream(p) << "x";
        ModelCatalogEntry e;
        e.id = "cat-" + std::to_string(i);
        e.display_name = "Display " + std::to_string(i);
        e.task = "coding";
        e.spec.model_path = p.string();
        entries.push_back(std::move(e));
    }
    ModelPool cat_pool;
    std::atomic<int> init_calls{0};
    std::atomic<bool> saw_partial{false}, stop_read{false};
    std::thread reader([&] {
        while (!stop_read.load(std::memory_order_acquire)) {
            for (const auto& s : cat_pool.all()) {
                const auto id = cat_pool.identity_of(*s);
                const bool bad = id.display_name.empty() || id.task.empty() ||
                                 cat_pool.spec_of(*s).model_path.empty() || !s->lifecycle;
                if (id.id.starts_with("cat-") && bad) saw_partial.store(true, std::memory_order_release);
            }
        }
    });
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    auto do_reg = [&] {
        (void)register_catalog_entries(cat_pool, entries, "", [&](ModelSlot& s) {
            init_calls.fetch_add(1);
            s.lifecycle = std::make_unique<ModelLifecycle>(cfg, [] {}, [] {});
        });
    };
    std::thread t1(do_reg), t2(do_reg);
    t1.join(), t2.join();
    stop_read.store(true, std::memory_order_release);
    reader.join();
    EXPECT(!saw_partial.load() && init_calls.load() == 6 && cat_pool.size() == 7);
    cat_pool.shutdown_all();

    // CORE-P0-5: load_active(true) evicts another loaded slot before loading the active slot.
    ModelPool load_pool;
    ModelSlot& a = load_pool.add("a", true);
    ModelSlot& b = load_pool.add("b", false);
    std::atomic<int> unloads_b{0}, loads_a{0};
    a.lifecycle = std::make_unique<ModelLifecycle>(cfg, [&] { loads_a++; }, [] {});
    b.lifecycle = std::make_unique<ModelLifecycle>(cfg, [] {}, [&] { unloads_b++; });
    EXPECT(b.lifecycle->load_now().empty());
    EXPECT(b.lifecycle->state() == ModelState::Loaded);
    const LoadResult lr = load_pool.load_active(true);
    EXPECT(lr.has_lifecycle && lr.ok && loads_a == 1 && unloads_b == 1);
    EXPECT(a.lifecycle->state() == ModelState::Loaded && b.lifecycle->state() == ModelState::Unloaded);

    // CORE-P2-5: co-resident mode (evict_others=false) does not hold swap_mu_ across load_now() / acquire_lease().
    Gate gate_a;
    ModelPool co_pool;
    ModelSlot& ca = co_pool.add("ca", true);
    ModelSlot& cb = co_pool.add("cb", false);
    ca.lifecycle = std::make_unique<ModelLifecycle>(cfg, [&] { gate_a.enter_and_wait(); }, [] {});
    cb.lifecycle = std::make_unique<ModelLifecycle>(cfg, [] {}, [] {});
    std::thread load_a_th([&] { (void)co_pool.acquire_lease(ca, false); });
    gate_a.wait_entered();
    // While ca is blocked inside load_now(), cb must acquire a lease immediately without blocking on swap_mu_.
    auto lb = co_pool.acquire_lease(cb, false);
    EXPECT(static_cast<bool>(lb));
    lb.lease.release();
    gate_a.release();
    load_a_th.join();
    load_pool.shutdown_all();
    co_pool.shutdown_all();
}

void test_coresident_remove_blocks_reload_vram_leak() {
    Gate unload_gate;
    ModelPool pool;
    pool.set_default_identity("anchor", "Anchor");
    ModelSlot& doomed = pool.add("doomed", false);

    std::atomic<int> loaded_now{0}, loads{0}, unloads{0};
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    doomed.lifecycle = std::make_unique<ModelLifecycle>(
        cfg,
        [&] {
            loads++;
            loaded_now++;
        },
        [&] {
            unload_gate.enter_and_wait();
            unloads++;
            loaded_now--;
        });

    const auto slot_ref = pool.find("doomed");
    EXPECT(slot_ref != nullptr && doomed.lifecycle->load_now().empty() && loaded_now.load() == 1);

    std::thread remover([&] {
        const RemoveResult rr = pool.remove("doomed");
        EXPECT(rr.found && rr.ok);
    });
    unload_gate.wait_entered();

    // Concurrent co-resident callers (evict_others=false) racing during remove() must never reload the removed slot.
    std::atomic<int> acquired{0};
    std::thread t1([&] { acquired += pool.acquire_lease(slot_ref, false) ? 1 : 0; });
    std::thread t2([&] { acquired += slot_ref->lifecycle->load_now().empty() ? 1 : 0; });
    std::thread t3([&] { acquired += pool.switch_to("doomed", false).ok ? 1 : 0; });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    unload_gate.release();
    for (std::thread* th : {&remover, &t1, &t2, &t3}) th->join();

    EXPECT(acquired.load() == 0 && loads.load() == 1 && unloads.load() == 1 && loaded_now.load() == 0);
    EXPECT(slot_ref->lifecycle->state() == ModelState::Exiting);
    pool.shutdown_all();
}

}  // namespace

namespace tona::server {
void test_model_pool_spec_sync();
}  // namespace tona::server

int main() {
    return tona::test::run("model_pool", [] {
        test_single_slot_pool();
        test_multi_slot_routing_and_claude_alias();
        test_exclusive_swap_drains_before_loading();
        test_concurrent_requests_serialize_swap();
        test_model_catalog_file_and_dir_scan();
        test_request_model_field();
        test_encoder_registry_hook();
        test_concurrent_remove_switch_lease_stress();
        test_catalog_publish_atomicity_and_load_active_and_coresident();
        test_coresident_remove_blocks_reload_vram_leak();
        tona::server::test_model_pool_spec_sync();
    });
}
