// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The head of the cache in graphics memory (core/setup/kv_head.cpp) against the engine's own planner
// (core/memory/kv_place.h KvSplit, policy kOrnithFamilyKvPolicy) for the cards of 8 to 24 GB and RAM of 16, 32 and 64
// GB, and the context the setup gives with it: the RAM holds exactly the positions above the head.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "core/context_plan.h"
#include "core/hw/hw_nvidia.h"
#include "core/memory/budget.h"
#include "core/memory/kv_place.h"
#include "core/memory/kv_rows.h"
#include "core/model_memory.h"
#include "core/setup/kv_head.h"
#include "core/setup/kv_plan.h"
#include "testing/test_support.h"

namespace in = tona::install;
namespace kv = tona::kvrows;
using namespace tona::test;

namespace {

constexpr double GB = 1e9;
constexpr double kGiB = 1.073741824;
constexpr const char* kBolt = "nemotron-bolt-74b-a9b-24gb";
constexpr const char* kOrnith = "ornith-1.5-35b-a3b";

in::Settings settings(const std::string& backend, const std::string& model, double card, double ram) {
    in::Settings s;
    s.backend = backend, s.model = model;
    s.vram_total_gb = card * kGiB;
    s.vram_gb = std::floor(s.vram_total_gb * 10) / 10;
    s.ram_gb = in::engine_ram_limit_gb(ram * kGiB);
    s.seqs = 1;
    s.drafter = model == kBolt ? "none" : "mtp";
    return s;
}

// What the engine's functions give for the same inputs, written out from their documented arguments
int64_t engine_head(const in::Settings& s) {
    const kv::Model& m = kv::model_of(s.model);
    const in::ModelMemoryProfile& mem = in::model_memory_of(s);
    const auto free_b = static_cast<int64_t>(std::max(0.0, s.vram_gb - mem.vram_base_gb) * GB);
    const auto reserve = static_cast<int64_t>(in::engine_reserve_gb(s) * GB);
    const auto min_slot = static_cast<size_t>(mem.min_slots * mem.vram_slot_gb * GB);
    const size_t row = static_cast<size_t>(m.hip.pos_bytes / m.layout.layers);
    const size_t mtp = s.drafter == "none" ? 0 : static_cast<size_t>(m.hip.drafter_vram_bytes);
    const tona::backend::KvLayout lay{static_cast<size_t>(m.layout.layers), mtp > 0 ? size_t{1} : size_t{0}, 262144,
                                      row, mtp};
    const size_t budget = tona::backend::KvSplit::keep_expert_minimum(
        tona::backend::KvSplit::default_budget(lay, free_b, reserve, tona::backend::kOrnithFamilyKvPolicy), free_b,
        reserve, min_slot);
    return tona::backend::KvSplit::plan(lay, budget).hot;
}

void test_setup_head_equals_the_engine_function() {
    for (const char* model : {kBolt, kOrnith})
        for (double card : {8.0, 12.0, 16.0, 24.0})
            for (double ram : {16.0, 32.0, 64.0}) {
                const in::Settings s = settings("hip", model, card, ram);
                EXPECT((in::kv_hot_cells("hip", s, 1)) == (engine_head(s)));
                EXPECT(in::kv_hot_cells("hip", s, 1) <= 128000);  // the policy's cover_cells
            }
}

// The pinned RAM is the positions above the head: with the context the setup gives, the cache above the head plus the
// experts and their overhead fit the limit, and one more grain of context would not
void test_ram_holds_the_positions_above_the_head() {
    for (const char* model : {kBolt, kOrnith})
        for (double card : {8.0, 12.0, 16.0, 24.0})
            for (double ram : {16.0, 32.0, 64.0}) {
                const in::Settings s = settings("hip", model, card, ram);
                const int ctx = in::plan_kv_context("hip", s);
                const int64_t hot = in::kv_hot_cells("hip", s, 1);
                const double per_pos = in::kv_bytes_per_pos("hip", model, s.drafter);
                const double pinned = static_cast<double>(std::max<int64_t>(0, ctx - hot)) * per_pos;
                const double room = std::max(0.0, s.ram_gb - in::model_memory_of(s).pin_all_gb()) * GB;
                if (ctx > in::kContextFloor && ctx < 262144) {
                    EXPECT(pinned <= room);
                    EXPECT(static_cast<double>(ctx + in::kContextGrain - hot) * per_pos > room);
                }
            }
}

void test_a_cache_without_head_stays_in_ram() {
    for (const char* model : {"coder-iq1_m", "qwen4-35b-a3b"})
        EXPECT((in::kv_hot_cells("hip", settings("hip", model, 16, 32), 1)) == (0));
}

// Bolt on a 32 GB machine: the 43K of the all-RAM count become the head plus the same cold bytes
void test_bolt_at_32gb_ram() {
    const in::Settings s = settings("hip", kBolt, 16, 32);
    EXPECT((in::kv_hot_cells("hip", s, 1)) == (128000));
    const int ctx = in::plan_kv_context("hip", s);
    EXPECT(ctx >= 128000 + 40000);
    // a second agent sits whole in RAM: the head counts once
    in::Settings two = s;
    two.seqs = 2;
    EXPECT(in::plan_kv_context("hip", two) <= ctx);
}

// The RAM at which the experts all stay pinned is the model's experts plus the engine's terms (core/memory/budget.h),
// no fixed overhead: Bolt pins from 17.05 + the terms, the Coder from 25.15 + the same terms
void test_pin_all_follows_the_engine_terms() {
    const double terms = tona::backend::RAM_SLACK_GB + tona::backend::prompt_reserve_gb() +
                         tona::backend::CACHE_MIN_GB + in::kProcessRamGb;
    for (const char* model : {kBolt, kOrnith, "coder-iq1_m", "qwen4-35b-a3b"}) {
        const in::ModelMemoryProfile& mem = in::model_memory_of(model);
        EXPECT(std::abs(mem.pin_all_gb() - (mem.experts_gb + terms + mem.ram_extra_gb)) < 1e-9);
    }
    EXPECT(in::model_memory_of(kBolt).pin_all_gb() < in::model_memory_of("coder-iq1_m").pin_all_gb());
    // a model without experts keeps its own RAM only
    EXPECT(std::abs(in::model_memory_of("ministral-3-14b").pin_all_gb() - 2.0) < 1e-9);
}

}  // namespace

// The driver's reserved memory per card: memory.reserved, else total less used less free (older drivers), else unknown
void test_reserved_rows() {
    std::vector<in::Gpu> g(1);
    g[0].vendor = "NVIDIA", g[0].vram_total = 16311LL << 20, g[0].vram_used = 100LL << 20;
    in::apply_reserved_rows(g, "464\n", "");
    EXPECT(g[0].vram_reserved == (464LL << 20));
    g[0].vram_reserved = 0;
    in::apply_reserved_rows(g, "", "15747\n");
    EXPECT(g[0].vram_reserved == (464LL << 20));
    g[0].vram_reserved = 0;
    in::apply_reserved_rows(g, "[N/A]\n", "[N/A]\n");
    EXPECT(g[0].vram_reserved == 0);
    // nvidia-smi on Windows ends its lines with CR LF
    in::apply_reserved_rows(g, "464\r\n", "");
    EXPECT(g[0].vram_reserved == (464LL << 20));
    g[0].vram_reserved = 0;
    in::apply_reserved_rows(g, "", "15747\r\n");
    EXPECT(g[0].vram_reserved == (464LL << 20));
}

int main() {
    return run("kv_head", [] {
        test_setup_head_equals_the_engine_function();
        test_ram_holds_the_positions_above_the_head();
        test_a_cache_without_head_stays_in_ram();
        test_bolt_at_32gb_ram();
        test_pin_all_follows_the_engine_terms();
        test_reserved_rows();
    });
}
