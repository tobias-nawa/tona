// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared parts of the mock tests for layer-boundary prefill yielding: tiny model harness, a backend that yields between
// layers, and job helpers. Include in one translation unit only.
#pragma once

#include <atomic>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/routes/http_util.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using tona::backend::PrefillYield;
using tona::server::Engine;
using tona::server::Generator;
using tona::server::Job;
using tona::test::TempDir;
using tona::test::lc::VOCAB;
using tona::test::lc::write_tiny_bolt;
using tona::test::preempt::PreemptBackend;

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

struct Harness {
    TempDir dir;
    std::unique_ptr<tona::ModelBase> model;
    std::unique_ptr<tona::Tokenizer> tok;
    const tona::server::ChatFormat* chat = nullptr;

    Harness() : dir("prefill_layer_yield") {
        const std::string path = write_tiny_bolt(dir, "tiny.gguf");
        model = tona::load_model(path);
        tok = std::make_unique<tona::Tokenizer>(model->gguf());
        chat = &tona::server::chat_format(model->chat_family());
    }
};

// Mock backend that supports mid-chunk layer-boundary yielding and checks loan/slot/resume invariants across yields.
class LayerYieldBackend : public PreemptBackend {
public:
    using PreemptBackend::PreemptBackend;
    bool layer_yield_on = true;
    int n_layers = 8;
    double ms_per_layer = 10.0;
    double* clock_ms = nullptr;
    bool loans_held = false;
    int prefill_calls = 0;
    int mid_layer_yields = 0;
    int recursive_yield_seen = 0;
    bool saw_fixed_window = false;
    std::vector<int> prefill_sizes;
    std::vector<int> yield_after_layers;
    std::vector<double> slice_durations;
    std::function<void(int slot, int layer)> on_layer_done;

    bool supports_prefill_layer_yield() const override { return layer_yield_on; }
    void set_prefill_yield(const PrefillYield& y) override { pf_yield_ = y; }

    void prefill(const int32_t* tok, int n, std::vector<float>* nll) override {
        prefill_calls++;
        prefill_sizes.push_back(n);
        const int our_slot = slot();
        double slice_t0 = now_ms();
        // Borrow slots for layered execution (only for prompts > 16 tokens; short requests run without loans)
        const bool layered = n > 16;
        if (layered) {
            EXPECT(!loans_held);
            loans_held = true;
        }
        for (int l = 0; l < n_layers; l++) {
            EXPECT(!layered || loans_held);
            if (clock_ms && layered) *clock_ms += ms_per_layer;
            if (on_layer_done) on_layer_done(our_slot, l);
            maybe_yield_layer(our_slot, l, layered, slice_t0);
        }
        if (layered) loans_held = false;
        PreemptBackend::prefill(tok, n, nll);
    }

private:
    void maybe_yield_layer(int our_slot, int l, bool layered, double& slice_t0) {
        if (!layered || l < 1 || l + 1 >= n_layers) return;
        const double elapsed = now_ms() - slice_t0;
        if (!pf_yield_.fn || pf_yield_.budget_ms <= 0 || elapsed < pf_yield_.budget_ms) return;
        if (pf_yield_.fixed_window) saw_fixed_window = true;
        loans_held = false;
        auto saved_yield = std::exchange(pf_yield_, {});
        mid_layer_yields++;
        yield_after_layers.push_back(l);
        slice_durations.push_back(elapsed);
        saved_yield.fn(saved_yield.fixed_window ? 0.0 : elapsed);
        if (pf_yield_.fn) recursive_yield_seen++;
        pf_yield_ = std::move(saved_yield);
        use_slot(our_slot);
        loans_held = true;
        slice_t0 = now_ms();
    }

    double now_ms() const { return pf_yield_.clock_ms ? pf_yield_.clock_ms() : (clock_ms ? *clock_ms : 0.0); }
    PrefillYield pf_yield_;
};

std::vector<int32_t> make_prompt(int len, int seed) {
    std::vector<int32_t> p;
    p.reserve((size_t)len);
    for (int i = 0; i < len; i++) p.push_back((i * 7 + seed) % 10);
    return p;
}

std::shared_ptr<Job> make_job(std::vector<int32_t> prompt, int max_tok, const std::string& role = "main") {
    auto j = std::make_shared<Job>();
    j->prompt = std::move(prompt);
    j->max_tokens = max_tok;
    j->smp.temperature = 0;
    j->role = role;
    return j;
}

std::string collect_job(Job& j) {
    std::string out;
    tona::server::drain(j, [&](const std::string& s) { return out += s, true; }, [] { return true; });
    return out;
}

[[maybe_unused]] bool job_done(Job& j) {
    std::lock_guard lk(j.mu);
    return j.done;
}

std::string run_solo(Harness& h, const std::vector<int32_t>& prompt, int max_tok) {
    PreemptBackend be(1, VOCAB, 2048, false);
    be.chunk = 64;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto j = make_job(prompt, max_tok);
    eng.submit(j);
    const std::string out = collect_job(*j);
    EXPECT(j->error.empty() && j->out_tokens == max_tok);
    return out;
}

}  // namespace
