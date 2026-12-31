// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Integration tests for Issue #570: Engine 1 Hz memory-pressure stash eviction and deadlock-free idle unload.
#include <atomic>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/lifecycle.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using tona::backend::HostSnap;
using tona::mem_pressure::Level;
using namespace tona::server;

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

class StashBackend final : public tona::backend::Backend {
public:
    StashBackend(uint32_t vocab, int64_t max_ctx, tona::backend::Info info = {"mock-pressure"})
        : vocab_(vocab), max_ctx_(max_ctx), info_(std::move(info)) {}

    tona::backend::Info info() const override { return info_; }
    const tona::backend::Stats& stats() const override { return stats_; }
    const float* forward(const int32_t* tok, int nb) override {
        pending_.assign(tok, tok + nb);
        logits_.assign(static_cast<size_t>(nb) * vocab_, -2.0f);
        for (int i = 0; i < nb; ++i) logits_[static_cast<size_t>(i) * vocab_ + 1] = 4.0f;
        return logits_.data();
    }
    const float* forward_multi(const int*, const int*, int, const int32_t*) override {
        throw std::runtime_error("unused");
    }
    void commit(int m) override {
        for (int i = 0; i < m; ++i) tokens_.push_back(pending_[static_cast<size_t>(i)]);
        pending_.clear();
    }
    void prefill(const int32_t* tok, int n, std::vector<float>*) override {
        tokens_.insert(tokens_.end(), tok, tok + n);
    }
    int prefill_chunk() const override { return 64; }
    void reset() override { tokens_.clear(), snap_tokens_.clear(), has_saved_ = false; }
    int64_t pos() const override { return static_cast<int64_t>(tokens_.size()); }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return tokens_; }
    void save_state() override { snap_tokens_ = tokens_, has_saved_ = true; }
    void load_state() override { tokens_ = snap_tokens_; }
    bool has_state() const override { return has_saved_; }
    const std::vector<int32_t>& snap_tokens() const override { return snap_tokens_; }
    const std::vector<int32_t>& snap_tokens_of(int) const override { return snap_tokens_; }
    void stash(HostSnap& out) const override {
        out = {};
        out.tokens = snap_tokens_;
        out.pos = static_cast<int64_t>(snap_tokens_.size());
        out.state.assign(64, 1);
        out.kv.assign(snap_tokens_.size() * 32, 2);
    }
    size_t stash_bytes() const override { return has_saved_ ? 64 + snap_tokens_.size() * 32 : 0; }
    void unstash(const HostSnap& in) override { tokens_ = snap_tokens_ = in.tokens, has_saved_ = true; }
    bool snap_fits(const HostSnap& in) const override { return in.pos >= 0 && in.pos <= max_ctx_; }
    size_t state_bytes() const override { return 64; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return 32; }

private:
    uint32_t vocab_;
    int64_t max_ctx_;
    tona::backend::Info info_;
    std::vector<int32_t> tokens_, pending_, snap_tokens_;
    std::vector<float> logits_;
    tona::backend::Stats stats_;
    bool has_saved_ = false;
};

template <class Pred>
bool wait_until(Pred&& pred, int limit_ms = 2000) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(limit_ms);
    while (!pred()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return true;
}

std::vector<int32_t> make_prompt(size_t n, int32_t seed) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>((i * 13 + static_cast<size_t>(seed) * 7) % 9 + 1);
    return out;
}

void test_tight_evicts_stash_and_critical_unloads_without_deadlock() {
    const tona::test::TempDir dir("pressure-evict");
    const std::string model_path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    const auto model = tona::load_model(model_path);
    const tona::Tokenizer tok(model->gguf());
    const tona::server::ChatFormat& chat = tona::server::chat_format(model->chat_family());

    EnvGuard g_free("TONA_TEST_FREE_RAM_GB", "100");
    EnvGuard g_ram("TONA_PROMPT_RAM_GB", "1");

    std::unique_ptr<StashBackend> be;
    std::unique_ptr<Generator> gen;
    std::unique_ptr<Engine> eng;
    std::atomic<int> level_raw{static_cast<int>(Level::Normal)};
    std::atomic<int> unloads{0};

    LifecycleConfig cfg;
    cfg.lazy_load = true;
    std::unique_ptr<ModelLifecycle> lc;
    lc = std::make_unique<ModelLifecycle>(
        cfg,
        [&] {
            tona::backend::Info pinned{"mock-pressure"};
            pinned.pinned_bytes = 10ull << 30;  // an unload frees more than the critical threshold
            be = std::make_unique<StashBackend>(tona::test::lc::VOCAB, 4096, pinned);
            gen = std::make_unique<Generator>(*model, *be, nullptr, tok, chat);
            // Create two stashed prompts in RAM (> stash_min = 1024 tokens) before handing the generator to Engine
            gen->prefill(make_prompt(1500, 1));
            gen->prefill(make_prompt(1500, 2));
            gen->prefill(make_prompt(1500, 3));
            eng = std::make_unique<Engine>(*gen, tok);
            eng->set_pressure_unload([p = lc.get()] { p->schedule_unload(); });
            eng->set_pressure_test_hook([&] { return static_cast<Level>(level_raw.load()); },
                                        std::chrono::milliseconds(15), 3);
        },
        [&] {
            // Destroying Engine joins Engine::th_; this would deadlock if Engine called unload synchronously.
            eng = nullptr;
            gen = nullptr;
            be = nullptr;
            unloads++;
        });

    EXPECT(lc->load_now().empty());
    EXPECT(gen->stashed() >= 1 && gen->stash_stats().held_bytes > 0);

    // Tight pressure proactively evicts RAM prompt checkpoints while keeping the model loaded
    level_raw.store(static_cast<int>(Level::Tight));
    EXPECT(wait_until([&] { return gen->stash_stats().entries == 0 && gen->stash_stats().held_bytes == 0; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    EXPECT(unloads == 0 && lc->state() == ModelState::Loaded);

    // Sustained Critical pressure (3 ticks while idle) triggers deadlock-free async unload on timer_th_
    level_raw.store(static_cast<int>(Level::Critical));
    EXPECT(wait_until([&] { return unloads == 1 && lc->state() == ModelState::Unloaded && eng == nullptr; }));
}

// An idle unload runs only when the host RAM it frees covers what is missing (#1642): with a reserve of 8 GB and 1 GB
// free the shortage is 1 GB (critical below 2 GB). A card with everything resident frees 0 and stays loaded; 10 GB of
// pinned buffers are freed and the model unloads.
bool critical_idle_unloads(const tona::backend::Info& info) {
    const tona::test::TempDir dir("pressure-unload");
    const std::string model_path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    const auto model = tona::load_model(model_path);
    const tona::Tokenizer tok(model->gguf());
    const tona::server::ChatFormat& chat = tona::server::chat_format(model->chat_family());
    EnvGuard g_free("TONA_TEST_FREE_RAM_GB", "1");

    std::unique_ptr<StashBackend> be;
    std::unique_ptr<Generator> gen;
    std::unique_ptr<Engine> eng;
    std::atomic<int> unloads{0};
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    std::unique_ptr<ModelLifecycle> lc;
    lc = std::make_unique<ModelLifecycle>(
        cfg,
        [&] {
            be = std::make_unique<StashBackend>(tona::test::lc::VOCAB, 4096, info);
            gen = std::make_unique<Generator>(*model, *be, nullptr, tok, chat);
            eng = std::make_unique<Engine>(*gen, tok);
            eng->set_pressure_unload([p = lc.get()] { p->schedule_unload(); });
            eng->set_pressure_test_hook([] { return Level::Critical; }, std::chrono::milliseconds(15), 3);
        },
        [&] {
            eng = nullptr;
            gen = nullptr;
            be = nullptr;
            unloads++;
        });
    EXPECT(lc->load_now().empty());
    const bool fired = wait_until([&] { return unloads == 1; }, 2000);
    if (!fired) EXPECT(lc->state() == ModelState::Loaded);
    return fired;
}

void test_unload_only_when_it_frees_enough() {
    tona::backend::Info resident{"mock-pressure"};  // a card with everything resident: nothing pinned
    EXPECT(resident.host_bytes_freed_by_unload() == 0);
    EXPECT(!critical_idle_unloads(resident));
    tona::backend::Info pinned{"mock-pressure"};
    pinned.pinned_bytes = 10ull << 30;
    EXPECT(critical_idle_unloads(pinned));
    tona::backend::Info mac{"mock-pressure"};  // unified memory: 20 GB of heap
    mac.vram_bytes = 40ull << 30;              // mostly the mapped weights file, which the system drops by itself
    mac.unified_heap_bytes = 20ull << 30;
    EXPECT(mac.host_bytes_freed_by_unload() == (20ull << 30));
    EXPECT(critical_idle_unloads(mac));
    // A Mac with an expert arena: 6 GB of buffers and 18 GB of arena are heap, 30 GB of file windows are not
    tona::backend::Info arena{"mock-pressure"};
    arena.vram_bytes = 54ull << 30;
    arena.unified_heap_bytes = (6ull + 18ull) << 30;
    EXPECT(arena.host_bytes_freed_by_unload() == (24ull << 30));
    EXPECT(critical_idle_unloads(arena));
    // The same Mac counting only the buffers frees too little to cover 1 GB, as the first version did
    arena.unified_heap_bytes = 512ull << 20;
    EXPECT(!critical_idle_unloads(arena));
}

}  // namespace

int main() {
    // The reserve is read once per process: 8 GB makes 2 GB the critical threshold
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "8");
    return tona::test::run("test_pressure_eviction", [] {
        test_tight_evicts_stash_and_critical_unloads_without_deadlock();
        test_unload_only_when_it_frees_enough();
    });
}
