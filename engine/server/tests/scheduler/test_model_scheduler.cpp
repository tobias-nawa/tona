// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for ModelScheduler (#67): co-residency formula, priority wait queue with SSE keepalive, auto-return timer,
// explicit yield, 409 coding_active app guard, and /status + /admin/yield HTTP integration.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <thread>

#include "models/model_registry.h"
#include "server/routes/http_util.h"
#include "server/server_context.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"
#include "watermark/detect.h"

namespace fs = std::filesystem;
using namespace tona::server;
using namespace std::chrono_literals;

namespace {

int g_fails = 0;

void check(bool ok, const char* expr, int line) {
    if (!ok) {
        fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        g_fails++;
    }
}

#undef EXPECT
#define EXPECT(x) check(static_cast<bool>(x), #x, __LINE__)

constexpr int64_t kGiB = 1024ll << 20;

bool wait_until(const std::function<bool()>& pred, std::chrono::milliseconds limit = 10000ms) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(10ms);
    }
    return pred();
}

void test_co_residency_formula() {
    // Small discrete (8 GB VRAM, 16 GB RAM): two 6 GB models do not fit concurrently
    const HardwareBudget small_hw{8 * kGiB, 16 * kGiB, false};
    EXPECT(!can_co_reside(small_hw, {6 * kGiB, 2 * kGiB}, {6 * kGiB, 2 * kGiB}));

    // Medium discrete (16 GB VRAM, 32 GB RAM): two 10 GB VRAM models exceed 14.4 GB budget
    const HardwareBudget med_hw{16 * kGiB, 32 * kGiB, false};
    EXPECT(!can_co_reside(med_hw, {10 * kGiB, 4 * kGiB}, {10 * kGiB, 4 * kGiB}));

    // Large discrete (24 GB VRAM, 64 GB RAM): 9 GB + 9 GB VRAM <= 21.6 GB, 8 GB + 8 GB RAM <= 54.4 GB
    const HardwareBudget large_hw{24 * kGiB, 64 * kGiB, false};
    EXPECT(can_co_reside(large_hw, {9 * kGiB, 8 * kGiB}, {9 * kGiB, 8 * kGiB}));

    // Large VRAM but tight RAM (24 GB VRAM, 16 GB RAM): RAM reserve (4 GB) leaves 12 GB < 14 GB needed
    const HardwareBudget tight_ram{24 * kGiB, 16 * kGiB, false};
    EXPECT(!can_co_reside(tight_ram, {9 * kGiB, 7 * kGiB}, {9 * kGiB, 7 * kGiB}));

    // Unified memory (Apple Silicon): 16 GB cannot fit 8 + 8 GB; 64 GB fits 20 + 20 GB (51.2 GB budget)
    const HardwareBudget mac16{0, 16 * kGiB, true};
    const HardwareBudget mac64{0, 64 * kGiB, true};
    EXPECT(!can_co_reside(mac16, {0, 8 * kGiB}, {0, 8 * kGiB}));
    EXPECT(can_co_reside(mac64, {0, 20 * kGiB}, {0, 20 * kGiB}));

    // Zero or invalid inputs always return false
    EXPECT(!can_co_reside({0, 64 * kGiB, false}, {4 * kGiB, 0}, {4 * kGiB, 0}));
    EXPECT(!can_co_reside(large_hw, {0, 0}, {4 * kGiB, 0}));

    // hardware_budget_from_status parses both discrete and unified system_status JSON
    const HardwareBudget parsed_d = hardware_budget_from_status(
        {{"gpu", {{"vram_total", double(24 * kGiB)}}}, {"ram", {{"total", double(64 * kGiB)}}}});
    EXPECT(parsed_d.vram_total_bytes == 24 * kGiB && parsed_d.ram_total_bytes == 64 * kGiB && !parsed_d.unified);
    const HardwareBudget parsed_u = hardware_budget_from_status(
        {{"gpu", {{"vram_total", -1.0}, {"unified", true}}}, {"ram", {{"total", double(64 * kGiB)}}}});
    EXPECT(parsed_u.unified && parsed_u.ram_total_bytes == 64 * kGiB);
}

void test_pool_co_resident_vs_exclusive() {
    ModelPool pool;
    std::atomic<int> loads_a{0}, unloads_a{0}, loads_b{0}, unloads_b{0};
    LifecycleConfig lcfg;
    lcfg.lazy_load = true;
    ModelSlot& a = *pool.active();
    pool.set_default_identity("coder", "Coder");
    a.lifecycle = std::make_unique<ModelLifecycle>(lcfg, [&] { loads_a++; }, [&] { unloads_a++; }, [] {});
    ModelSlot& b = pool.add("chat");
    b.lifecycle = std::make_unique<ModelLifecycle>(lcfg, [&] { loads_b++; }, [&] { unloads_b++; }, [] {});

    // Co-resident leasing (evict_others=false) keeps both slots loaded without unloading A
    {
        auto la = pool.acquire_lease(a, false);
        auto lb = pool.acquire_lease(b, false);
        EXPECT(la && lb);
        EXPECT(loads_a == 1 && loads_b == 1 && unloads_a == 0 && unloads_b == 0);
    }
    // Exclusive switch (evict_others=true) unloads B when switching to A
    const SwitchResult sw = pool.switch_to("coder", true);
    EXPECT(sw.ok && unloads_b == 1 && unloads_a == 0);
    pool.shutdown_all();
}

void test_wait_queue_keepalive_and_yield() {
    SchedulerConfig cfg;
    cfg.auto_return = 0ms;  // manual yield only in this test
    cfg.keepalive_interval = 20ms;
    ModelScheduler sched(cfg);

    auto app = sched.enter_app("chat-model");
    EXPECT(sched.owner() == GpuOwner::App && sched.should_hold_coding());

    std::atomic<int> pings{0};
    std::atomic<int> res_code{-1};
    std::thread coder([&] {
        const auto r = sched.wait_coding_turn("coder-model", [&] {
            pings++;
            return true;
        });
        res_code = static_cast<int>(r);
    });

    EXPECT(wait_until([&] { return sched.snapshot(false).coding_waiting == 1 && pings >= 2; }));
    const SchedulerSnapshot snap = sched.snapshot(false);
    EXPECT(snap.coding_waiting == 1 && snap.waiting_since_s > 0.0 && snap.waiting_model == "coder-model");
    const json sj = scheduler_json(snap);
    EXPECT(sj["owner"] == "app" && sj["coding_waiting"] == 1 && sj["waiting_model"] == "coder-model");

    EXPECT(sched.yield_to_coding() == 1);
    coder.join();
    EXPECT(res_code == static_cast<int>(ModelScheduler::WaitResult::Acquired));
    EXPECT(sched.owner() == GpuOwner::Coding && sched.snapshot(false).coding_waiting == 0);
    app.release();
}

void test_wait_queue_cancel_on_disconnect() {
    SchedulerConfig cfg;
    cfg.auto_return = 0ms;
    cfg.keepalive_interval = 15ms;
    ModelScheduler sched(cfg);
    sched.set_owner(GpuOwner::App, "chat");

    std::atomic<int> pings{0};
    const auto res = sched.wait_coding_turn("coder", [&] { return ++pings < 2; });
    EXPECT(res == ModelScheduler::WaitResult::Cancelled);
    EXPECT(sched.snapshot(false).coding_waiting == 0 && sched.owner() == GpuOwner::App);
}

void test_auto_return_timer() {
    SchedulerConfig cfg;
    cfg.auto_return = 80ms;
    cfg.keepalive_interval = 20ms;
    ModelScheduler sched(cfg);

    auto app = sched.enter_app("chat");
    std::atomic<bool> done{false};
    std::thread coder([&] {
        const auto r = sched.wait_coding_turn("coder", [] { return true; });
        EXPECT(r == ModelScheduler::WaitResult::Acquired);
        done = true;
    });

    EXPECT(wait_until([&] { return sched.snapshot(false).coding_waiting == 1; }));
    // While app request is actively streaming, auto-return must not steal the GPU
    std::this_thread::sleep_for(110ms);
    EXPECT(!done.load() && sched.owner() == GpuOwner::App);

    // Once app chat finishes and goes idle, auto-return hands GPU back after ~80 ms
    app.release();
    EXPECT(wait_until([&] { return done.load(); }, 2000ms));
    coder.join();
    EXPECT(sched.owner() == GpuOwner::Coding && sched.snapshot(false).coding_waiting == 0);
}

void test_footprint_and_coresidency_override() {
    const fs::path dir = fs::temp_directory_path() / "tona-test-sched-fp";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const fs::path f1 = dir / "m-00001-of-00002.gguf";
    const fs::path f2 = dir / "m-00002-of-00002.gguf";
    {
        std::ofstream(f1, std::ios::binary) << std::string(1000, 'a');
        std::ofstream(f2, std::ios::binary) << std::string(1000, 'b');
    }
    ModelSlot slot;
    slot.spec.model_path = f1.string();
    const ModelFootprint fp_d = estimate_slot_footprint(slot, false);
    const ModelFootprint fp_u = estimate_slot_footprint(slot, true);
    EXPECT(fp_d.vram_bytes == 2300 && fp_d.ram_bytes == 575);
    EXPECT(fp_u.vram_bytes == 0 && fp_u.ram_bytes == 2300);

    SchedulerConfig cfg;
    cfg.co_resident_override = 1;
    ModelScheduler sched(cfg);
    sched.update_co_residency({8 * kGiB, 16 * kGiB, false}, {6 * kGiB, 0}, {6 * kGiB, 0});
    EXPECT(sched.co_resident());
    cfg.co_resident_override = 0;
    sched.configure(cfg);
    sched.update_co_residency({48 * kGiB, 128 * kGiB, false}, {4 * kGiB, 0}, {4 * kGiB, 0});
    EXPECT(!sched.co_resident());

    // Multi-slot co-residency: 3 slots where slot[0] + slot[1] fit but slot[0] + slot[1] + slot[2] exceed budget.
    cfg.co_resident_override = -1;
    sched.configure(cfg);
    const HardwareBudget gpu16{16 * kGiB, 64 * kGiB, false};
    sched.update_co_residency(gpu16, {{6 * kGiB, 0}, {6 * kGiB, 0}});
    EXPECT(sched.co_resident());
    sched.update_co_residency(gpu16, {{6 * kGiB, 0}, {6 * kGiB, 0}, {6 * kGiB, 0}});
    EXPECT(!sched.co_resident());
    const HardwareBudget unified32{0, 32 * kGiB, true};
    sched.update_co_residency(unified32, {{0, 10 * kGiB}, {0, 10 * kGiB}});
    EXPECT(sched.co_resident());
    sched.update_co_residency(unified32, {{0, 10 * kGiB}, {0, 10 * kGiB}, {0, 10 * kGiB}});
    EXPECT(!sched.co_resident());
    fs::remove_all(dir, ec);
}

struct TestServer {
    ServerContext ctx;
    std::atomic<int> loads_coder{0}, unloads_coder{0};
    std::atomic<int> loads_app{0}, unloads_app{0};
    int port = 0;
    std::thread th;

    TestServer() {
        ctx.opt.host = "127.0.0.1";
        ctx.opt.ctx = 16384;
        SchedulerConfig scfg;
        scfg.auto_return = 0ms;
        scfg.keepalive_interval = 20ms;
        ctx.scheduler.configure(scfg);
        LifecycleConfig lcfg;
        lcfg.lazy_load = true;
        ModelSlot& coder = *ctx.active();
        ctx.pool.set_default_identity("coder-iq1_m", "Coder");
        coder.lifecycle =
            std::make_unique<ModelLifecycle>(lcfg, [this] { loads_coder++; }, [this] { unloads_coder++; }, [] {});
        ModelSlot& app = ctx.pool.add("ornith-35b");
        app.display_name = "Ornith 35B";
        app.lifecycle =
            std::make_unique<ModelLifecycle>(lcfg, [this] { loads_app++; }, [this] { unloads_app++; }, [] {});
        register_gate(ctx);
        register_status_routes(ctx);
        register_openai_routes(ctx);
        register_anthropic_routes(ctx);
        port = ctx.svr.bind_to_any_port("127.0.0.1");
        ctx.opt.port = port;
        th = std::thread([this] { ctx.svr.listen_after_bind(); });
        ctx.svr.wait_until_ready();
    }

    ~TestServer() {
        ctx.scheduler.shutdown();
        ctx.svr.stop();
        if (th.joinable()) th.join();
        ctx.pool.shutdown_all();
    }
};

void test_http_coding_guard() {
    TestServer ts;
    httplib::Client cli("127.0.0.1", ts.port);
    cli.set_read_timeout(5, 0);

    auto cg = ts.ctx.coding.enter("coder-iq1_m", "my-repo");
    auto st = cli.Get("/status");
    EXPECT(st && st->status == 200);
    const json sj = json::parse(st->body);
    EXPECT(sj["coding_active"] == true && sj["coding_project"] == "my-repo");
    EXPECT(sj["scheduler"]["co_resident"] == false && sj["scheduler"]["coding_active"] == true);

    const httplib::Headers app_h = {{"X-Tona-Client", "app"}};
    auto r409 = cli.Post("/v1/chat/completions", app_h, R"({"model":"ornith-35b","messages":[]})", "application/json");
    EXPECT(r409 && r409->status == 409);
    EXPECT(r409->get_header_value("X-Tona-Error-Code") == "coding_active");
    const json ej = json::parse(r409->body);
    EXPECT(!ej.contains("type") && ej["error"].is_object());
    EXPECT(ej["error"]["type"] == "conflict_error" && ej["error"]["code"] == "coding_active");
    EXPECT(ej["error"]["details"]["coding_active"] == true && ej["error"]["details"]["coding_model"] == "coder-iq1_m");
    EXPECT(ej["error"]["details"]["coding_project"] == "my-repo");
    EXPECT(ej["error"]["details"]["retry_after_ms"].get<int64_t>() > 0);

    auto s409 = cli.Post("/admin/switch", R"({"model":"ornith-35b","if_idle":true})", "application/json");
    EXPECT(s409 && s409->status == 409 && s409->get_header_value("X-Tona-Error-Code") == "coding_active");
    EXPECT(json::parse(s409->body)["coding_project"] == "my-repo");

    ts.ctx.scheduler.set_co_resident(true);
    auto r_co = cli.Post("/v1/chat/completions", app_h, R"({"model":"ornith-35b","messages":[]})", "application/json");
    EXPECT(r_co && r_co->status != 409);
    ts.ctx.scheduler.set_co_resident(false);

    const httplib::Headers force_h = {{"X-Tona-Client", "app"}, {"X-Tona-Force", "1"}};
    auto r_force =
        cli.Post("/v1/chat/completions", force_h, R"({"model":"ornith-35b","messages":[]})", "application/json");
    EXPECT(r_force && r_force->status != 409);
}

bool wait_or_shutdown(TestServer& ts, const std::function<bool()>& pred) {
    const bool ok = wait_until(pred, 10000ms);
    if (!ok) ts.ctx.scheduler.shutdown();
    return ok;
}

void test_http_yield_and_sse_keepalive() {
    TestServer ts;
    httplib::Client cli("127.0.0.1", ts.port);
    cli.set_read_timeout(5, 0);

    auto sw_app = cli.Post("/admin/switch", R"({"model":"ornith-35b"})", "application/json");
    EXPECT(sw_app && sw_app->status == 200 && ts.loads_app >= 1);
    ts.ctx.scheduler.set_owner(GpuOwner::App, "ornith-35b");

    std::string stream_body;
    std::atomic<int> stream_status{0};
    std::thread coding_th([&] {
        httplib::Client c2("127.0.0.1", ts.port);
        c2.set_read_timeout(5, 0);
        const httplib::Headers ch = {{"X-Tona-Project", "my-repo"}};
        auto res = c2.Post("/v1/chat/completions", ch,
                           R"({"model":"coder-iq1_m","stream":true,"messages":[{"role":"user","content":"hi"}]})",
                           "application/json");
        if (res) {
            stream_status = res->status;
            stream_body = res->body;
        }
    });

    EXPECT(wait_or_shutdown(ts, [&] {
        auto r = cli.Get("/status");
        return r && r->status == 200 && json::parse(r->body)["scheduler"]["coding_waiting"] == 1;
    }));
    std::this_thread::sleep_for(300ms);

    auto yres = cli.Post("/admin/yield", "{}", "application/json");
    EXPECT(yres && yres->status == 200 && json::parse(yres->body)["woken"] == 1);
    coding_th.join();
    EXPECT(stream_status == 200 && stream_body.contains(": parked"));
    EXPECT(ts.unloads_app >= 1 && ts.loads_coder >= 1);

    auto sw2 = cli.Post("/admin/switch", R"({"model":"ornith-35b"})", "application/json");
    EXPECT(sw2 && sw2->status == 200);
    ts.ctx.scheduler.set_owner(GpuOwner::App, "ornith-35b");
    const int loads_before = ts.loads_coder.load();
    auto y2 = cli.Post("/admin/switch", R"({"target":"coding"})", "application/json");
    EXPECT(y2 && y2->status == 200 && json::parse(y2->body)["status"] == "yielded");
    EXPECT(ts.loads_coder.load() == loads_before + 1);
    refresh_scheduler_co_residency(ts.ctx);
}

void test_http_anthropic_guard_and_ping() {
    TestServer ts;
    httplib::Client cli("127.0.0.1", ts.port);
    cli.set_read_timeout(5, 0);

    {
        auto cg = ts.ctx.coding.enter("coder-iq1_m", "my-repo");
        const httplib::Headers app_h = {{"X-Tona-Client", "app"}};
        auto r409 = cli.Post("/v1/messages", app_h, R"({"model":"ornith-35b","messages":[]})", "application/json");
        EXPECT(r409 && r409->status == 409 && r409->get_header_value("X-Tona-Error-Code") == "coding_active");
        const json aj = json::parse(r409->body);
        EXPECT(aj["type"] == "error" && aj["error"]["type"] == "conflict_error" &&
               aj["error"]["code"] == "coding_active");
        EXPECT(aj["error"]["details"]["coding_active"] == true &&
               aj["error"]["details"]["coding_model"] == "coder-iq1_m" &&
               aj["error"]["details"]["coding_project"] == "my-repo");
        EXPECT(aj["error"]["details"]["retry_after_ms"].get<int64_t>() > 0);

        auto c409 =
            cli.Post("/v1/messages/count_tokens", app_h, R"({"model":"ornith-35b","messages":[]})", "application/json");
        EXPECT(c409 && c409->status == 409 && c409->get_header_value("X-Tona-Error-Code") == "coding_active");
        EXPECT(json::parse(c409->body)["type"] == "error" &&
               json::parse(c409->body)["error"]["code"] == "coding_active");
    }

    auto sw = cli.Post("/admin/switch", R"({"model":"ornith-35b"})", "application/json");
    EXPECT(sw && sw->status == 200);
    ts.ctx.scheduler.set_owner(GpuOwner::App, "ornith-35b");

    std::string body;
    std::atomic<int> status{0};
    std::thread coder([&] {
        httplib::Client c2("127.0.0.1", ts.port);
        c2.set_read_timeout(5, 0);
        const httplib::Headers ch = {{"X-Tona-Project", "my-repo"}};
        auto r = c2.Post(
            "/v1/messages", ch,
            R"({"model":"coder-iq1_m","stream":true,"max_tokens":16,"messages":[{"role":"user","content":"hi"}]})",
            "application/json");
        if (r) {
            status = r->status;
            body = r->body;
        }
    });
    EXPECT(wait_or_shutdown(ts, [&] { return ts.ctx.scheduler.snapshot(false).coding_waiting == 1; }));
    std::this_thread::sleep_for(300ms);
    auto y = cli.Post("/admin/yield", "{}", "application/json");
    EXPECT(y && y->status == 200);
    coder.join();
    EXPECT(status == 200 && body.contains("event: ping"));
}

void test_watermark_detect_survives_secondary_unload() {
    tona::test::TempDir dir("wm_secondary_unload");
    const std::string path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    TestServer ts;
    ts.ctx.opt.lazy_load = true;
    auto primary = ts.ctx.active();
    auto secondary = ts.ctx.pool.find("ornith-35b");
    EXPECT(primary && secondary);
    EXPECT(primary->lifecycle->load_now().empty());
    primary->model = tona::load_model(path);
    primary->tok = std::make_unique<tona::Tokenizer>(primary->model->gguf());
    primary->wm_gates = tona::watermark::gate_tables(*primary->tok);
    ts.ctx.ready = true;

    EXPECT(secondary->lifecycle->load_now().empty());
    secondary->lifecycle->request_unload();
    // Simulate a secondary-slot unload flipping global ctx.ready while primary stays loaded.
    ts.ctx.ready = false;

    httplib::Client cli("127.0.0.1", ts.port);
    auto r = cli.Post("/v1/watermark/detect", R"({"text":"hello world"})", "application/json");
    EXPECT(r && r->status == 200);
    if (r && r->status == 200) {
        const json j = json::parse(r->body);
        EXPECT(j.contains("verdict") && j.contains("tokens") && j.contains("score"));
    }
    primary->reset_runtime();
}

void test_refresh_coresidency_and_count_tokens_turn() {
    // Finding 6: < 2 slots resets co_resident_ to false; exec_models_refresh refreshes co-residency when added > 0.
    {
        ServerContext ctx;
        ctx.scheduler.set_co_resident(true);
        refresh_scheduler_co_residency(ctx);
        EXPECT(!ctx.scheduler.co_resident());
        SchedulerConfig cfg;
        cfg.co_resident_override = 1;
        ctx.scheduler.configure(cfg);
        ctx.scheduler.set_co_resident(false);
        ctx.refresh_models = [&] {
            ctx.pool.add("extra-slot");
            return size_t{1};
        };
        const ControlResponse r = exec_models_refresh(ctx);
        EXPECT(r.status == 200 && ctx.scheduler.co_resident());
    }
    // Finding 7: coding-agent /v1/messages/count_tokens waits while App owns GPU instead of evicting App slot.
    TestServer ts;
    httplib::Client cli("127.0.0.1", ts.port);
    cli.set_read_timeout(5, 0);
    auto sw = cli.Post("/admin/switch", R"({"model":"ornith-35b"})", "application/json");
    EXPECT(sw && sw->status == 200);
    const int unloads_before = ts.unloads_app.load();
    ts.ctx.scheduler.set_owner(GpuOwner::App, "ornith-35b");
    std::atomic<int> ct_status{0};
    std::thread ct([&] {
        httplib::Client c2("127.0.0.1", ts.port);
        c2.set_read_timeout(5, 0);
        auto r = c2.Post("/v1/messages/count_tokens", {{"X-Tona-Project", "my-repo"}},
                         R"({"model":"coder-iq1_m","messages":[{"role":"user","content":"hi"}]})", "application/json");
        if (r) ct_status = r->status;
    });
    EXPECT(wait_or_shutdown(ts, [&] { return ts.ctx.scheduler.snapshot(false).coding_waiting == 1; }));
    EXPECT(ts.unloads_app.load() == unloads_before);
    auto y = cli.Post("/admin/yield", "{}", "application/json");
    EXPECT(y && y->status == 200);
    ct.join();
    EXPECT(ct_status == 503 && ts.ctx.scheduler.owner() == GpuOwner::Coding);
}

}  // namespace

int main() {
    try {
        test_co_residency_formula();
        test_pool_co_resident_vs_exclusive();
        test_wait_queue_keepalive_and_yield();
        test_wait_queue_cancel_on_disconnect();
        test_auto_return_timer();
        test_footprint_and_coresidency_override();
        test_http_coding_guard();
        test_http_yield_and_sse_keepalive();
        test_http_anthropic_guard_and_ping();
        test_watermark_detect_survives_secondary_unload();
        test_refresh_coresidency_and_count_tokens_turn();
    } catch (const std::exception& e) {
        return fprintf(stderr, "model_scheduler: exception: %s\n", e.what()), 1;
    }
    if (g_fails > 0) return fprintf(stderr, "model_scheduler: %d failures\n", g_fails), 1;
    return fprintf(stderr, "model_scheduler: all passed\n"), 0;
}
