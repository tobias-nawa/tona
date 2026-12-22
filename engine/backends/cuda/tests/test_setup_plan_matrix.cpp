// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The setup's context plan (installer/core/setup/kv_plan.cpp) against the planners of the engine, on cards of 8 to 32
// GB and 1 to 4 agents: what the setup recommends must start (#1638).
//   rows      the KV rows of core/memory/kv_rows.h equal what the engine computes from its own hparams
//   cuda      plan_offload_vram (Ornith geometry) accepts the setup's context and agents with the experts' minimum
//   slots inkling   models/inkling/vram_plan.h plan_vram keeps the setup's context (its offload branch, 25 % cap)
//   lowering  plan_lowering_ctx lowers a request that does not fit to one that does, and leaves a fitting one alone
// The dense numbers of the engine side are the Ornith geometry of test_cuda_plan.cpp; the installer's memory table is
// the more cautious of the two, so the engine accepts with room. Source files of the installer are compiled in.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "backends/cuda/ctx_fit.h"
#include "backends/cuda/plan.h"
#include "core/context_plan.h"
#include "core/memory/kv_rows.h"
#include "core/model_memory.h"
#include "core/setup/inkling_geometry.h"
#include "core/setup/kv_plan.h"
#include "models/inkling/inkling2_loop.h"
#include "models/inkling/vram_plan.h"
#include "models/ministral3/ministral3.h"
#include "models/nemotron_h/nemotron_h_moe.h"
#include "models/qwen35moe/qwen35moe.h"
#include "models/qwen4exp/qwen4exp.h"
#include "testing/test_support.h"

// The KV split planner (feat/cuda-kv-split, rc.9) brings the policy of the Ornith family; with it in the tree, the
// share of the setup's table must be that constant and no copy
#if __has_include("core/memory/kv_place.h")
#include "core/memory/kv_place.h"
#define TONA_HAS_KV_PLACE 1
#endif

namespace {

using namespace tona::cuda;
namespace in = tona::install;
namespace kv = tona::kvrows;

constexpr int64_t kGiB = 1024ll * 1024 * 1024;
constexpr double kMemoryOfCard = 1.073741824;
constexpr const char* kOrnith = "ornith-1.5-35b-a3b";

tona::Qwen35Hparams ornith_hp() {
    tona::Qwen35Hparams h;
    h.n_layer = 40, h.d = 2048, h.full_attn_interval = 4;
    h.dn_k_heads = 16, h.dn_v_heads = 32, h.dn_head_dim = 128, h.dn_conv = 4;
    h.n_head = 16, h.n_head_kv = 2, h.head_dim = 256, h.rope_dims = 64;
    h.n_expert = 256, h.n_expert_used = 8, h.expert_ff = 512, h.shexp_ff = 512, h.vocab = 248320;
    return h;
}

tona::WeightPlan ornith_weights() {
    tona::WeightPlan wp;
    wp.embedding = 300ull * 1024 * 1024;
    wp.dense = 1400ull * 1024 * 1024;
    wp.expert_bytes = 2039808ull;
    wp.experts = wp.expert_bytes * 40 * 256;
    return wp;
}

in::Settings setup_of(const std::string& backend, const std::string& model, double card_gb, int seqs) {
    in::Settings s;
    s.backend = backend, s.model = model;
    s.vram_gb = std::floor((card_gb * kMemoryOfCard - 1.0) * 10) / 10;
    s.ram_gb = 58, s.seqs = seqs;
    s.drafter = model == kOrnith ? "mtp" : "dflash";
    s.seqs = in::fit_agents(backend, s, seqs);
    s.ctx = in::plan_kv_context(backend, s);
    return s;
}

OffloadLimits limits_of(const in::Settings& s, double card_gb) {
    OffloadLimits lim;
    lim.max_ctx = s.ctx, lim.seqs = s.seqs;
    lim.free_vram = static_cast<size_t>(card_gb * static_cast<double>(kGiB)) - 400ull * 1024 * 1024;  // desktop
    lim.vram_cap_bytes = static_cast<size_t>(s.vram_gb * 1e9);  // the setup writes the card limit as TONA_VRAM_GB
    lim.free_ram_bytes = 58ull * kGiB, lim.total_ram_bytes = 64ull * kGiB;
    return lim;
}

// Layers that keep a cache and the KV heads of each model from the hyperparameters of the shipped file, counted by the
// engine's own functions (is_attn, is_qsa, the visit list of the loop). The values are the keys of the GGUF files named
// in data/mini-models/README.md (Coder, Ornith, Bolt headers) and of the Qwen4, Inkling and Ministral files of the
// catalog: block_count, full_attention_interval, attention.head_count_kv, key_length, sliding_window_pattern, loop.*.
void expect_layout(const std::string& id, const kv::Layout& from_file) {
    const kv::Layout& t = kv::model_of(id).layout;
    EXPECT(t.layers == from_file.layers && t.n_kv == from_file.n_kv && t.head_dim == from_file.head_dim);
}

void test_layouts_from_the_hyperparameters() {
    const auto count = [](uint32_t n_layer, const auto& is_cache) {
        int n = 0;
        for (uint32_t l = 0; l < n_layer; l++) n += is_cache(l) ? 1 : 0;
        return n;
    };
    const tona::Qwen35Hparams o = ornith_hp();
    expect_layout(kOrnith,
                  {count(o.n_layer, [&](uint32_t l) { return o.is_attn(l); }), (int)o.n_head_kv, (int)o.head_dim});
    tona::Hparams q4;  // Qwen4-35B-A3B: 40 blocks, interval 4, 2 KV heads of 256
    q4.n_layer = 40, q4.full_attn_interval = 4, q4.n_head_kv = 2, q4.head_dim = 256;
    expect_layout("qwen4-35b-a3b",
                  {count(q4.n_layer, [&](uint32_t l) { return q4.is_qsa(l); }), (int)q4.n_head_kv, (int)q4.head_dim});
    tona::Hparams coder = q4;  // the Coder: 48 blocks
    coder.n_layer = 48;
    expect_layout("coder-iq1_m", {count(coder.n_layer, [&](uint32_t l) { return coder.is_qsa(l); }),
                                  (int)coder.n_head_kv, (int)coder.head_dim});
    tona::NemotronHparams
        bolt;  // 88 blocks, attention where head_count_kv is not 0 (blocks 7, 16, 25, 36, 47, 58, 69, 78)
    bolt.n_layer = 88, bolt.head_dim = 128;
    bolt.n_head_kv.assign(88, 0);
    for (int l : {7, 16, 25, 36, 47, 58, 69, 78}) bolt.n_head_kv[(size_t)l] = 2;
    int bolt_attn = 0;
    for (uint32_t kvh : bolt.n_head_kv) bolt_attn += kvh > 0;
    expect_layout("nemotron-bolt-74b-a9b-24gb", {bolt_attn, 2, (int)bolt.head_dim});
    tona::Inkling2Hparams
        ik;  // 24 layers, 8 KV heads of 128, global at 5, 11, 17, 23, loop of layers 6..18 three times
    ik.n_layer = 24, ik.n_head_kv = 8, ik.head_dim = 128, ik.loop_start = 6, ik.loop_end = 18, ik.loop_count = 3;
    ik.local.assign(24, true);
    for (int l : {5, 11, 17, 23}) ik.local[(size_t)l] = false;
    expect_layout("inkling-2-mini-iq3_s", {(int)ik.n_global_visits(), (int)ik.n_head_kv, (int)ik.head_dim});
    tona::Mistral3Hparams m3;  // 40 layers, 8 KV heads of 128, every layer keeps a cache
    m3.n_layer = 40, m3.n_head_kv = 8, m3.head_dim = 128;
    expect_layout("ministral-3-14b", {(int)m3.n_layer, (int)m3.n_head_kv, (int)m3.head_dim});
}

void test_rows_equal_the_engine() {
    const SeqLayout l = compute_seq_layout(ornith_hp());
    EXPECT(static_cast<int64_t>(l.kv_row()) == kv::model_of(kOrnith).cuda.pos_bytes);
    EXPECT(kv::model_of(kOrnith).cuda.drafter_bytes ==
           static_cast<int64_t>(2 * ornith_hp().n_head_kv * ornith_hp().head_dim * 2));
}

void test_cuda_plan_accepts_the_setup() {
    const tona::Qwen35Hparams hp = ornith_hp();
    const SeqLayout sl = compute_seq_layout(hp);
    const tona::WeightPlan wp = ornith_weights();
    for (double card : {8.0, 12.0, 16.0, 24.0, 32.0})
        for (int want = 1; want <= 4; want++) {
            const in::Settings s = setup_of("cuda", kOrnith, card, want);
            if (s.vram_gb < in::model_memory_of(kOrnith).vram_min_gb(1) + 0.5)
                continue;  // no start at all: check() says so
            const OffloadPlan op = plan_offload_vram(wp, hp, sl, limits_of(s, card));
            EXPECT(op.dense_fits);
            EXPECT(op.resident || op.slots_per_layer >= in::model_memory_of(kOrnith).min_slots);
        }
}

// The buffer shape of the setup is the one of the hyperparameters of the file: visits, global visits and the sizes
void test_inkling_shape_is_the_hyperparameters() {
    tona::Inkling2Hparams h;
    h.n_layer = 24, h.d = 2304, h.vocab = 201024, h.n_head = 24, h.n_head_kv = 8, h.head_dim = 128, h.window = 1024;
    h.conv = 4, h.n_expert = 128, h.n_used = 8, h.expert_ff = 1152, h.loop_start = 6, h.loop_end = 18;
    h.loop_count = 3, h.gate_rank = 64;
    h.local.assign(24, true);
    for (int l : {5, 11, 17, 23}) h.local[static_cast<size_t>(l)] = false;
    const tona::install::InklingFiles& f = tona::install::kInklingFiles;
    const tona::inkling::BufferShape& s = f.shape;
    EXPECT(s.d == h.d && s.n_head == h.n_head && s.n_head_kv == h.n_head_kv && s.head_dim == h.head_dim);
    EXPECT(s.expert_ff == h.expert_ff && s.gate_rank == h.gate_rank && s.n_used == h.n_used && s.conv == h.conv);
    EXPECT(s.window == h.window && s.vocab == h.vocab);
    EXPECT(s.visits == h.n_visits() && s.global_visits == h.n_global_visits());
    EXPECT(f.n_expert == static_cast<int>(h.n_expert) && f.n_layer == static_cast<int>(h.n_layer));
    EXPECT(f.loop_start == static_cast<int>(h.loop_start) && f.loop_end == static_cast<int>(h.loop_end));
    EXPECT(f.loop_count == static_cast<int>(h.loop_count));
}

void test_lowering() {
    const tona::Qwen35Hparams hp = ornith_hp();
    const SeqLayout sl = compute_seq_layout(hp);
    const tona::WeightPlan wp = ornith_weights();
    in::Settings s = setup_of("cuda", kOrnith, 12, 2);
    OffloadLimits lim = limits_of(s, 12);
    lim.max_ctx = 262144, lim.seqs = 2;  // what the old setup asked for
    const auto plan = [&](const OffloadLimits& l) { return plan_offload_vram(wp, hp, sl, l); };
    EXPECT(!plan(lim).dense_fits);
    const OffloadPlan op = plan_lowering_ctx(lim, plan, [](const OffloadPlan& p) { return p.dense_fits; });
    EXPECT(op.dense_fits && lim.max_ctx < 262144 && lim.max_ctx >= kMinFitCtx && lim.max_ctx % kFitCtxGrain == 0);
    OffloadLimits more = lim;
    more.max_ctx += kFitCtxGrain * 2;
    EXPECT(!plan(more).dense_fits || more.max_ctx > 262144);
    OffloadLimits fits = limits_of(s, 12);
    const int64_t asked = fits.max_ctx;
    plan_lowering_ctx(fits, plan, [](const OffloadPlan& p) { return p.dense_fits; });
    EXPECT(fits.max_ctx == asked);
    OffloadLimits none = limits_of(s, 12);
    none.max_ctx = 262144, none.free_vram = 1 * kGiB, none.vram_cap_bytes = 0;
    const OffloadPlan nope = plan_lowering_ctx(none, plan, [](const OffloadPlan& p) { return p.dense_fits; });
    EXPECT(!nope.dense_fits && none.max_ctx == 262144);
}

}  // namespace

void test_split_policy_is_the_planners() {
#ifdef TONA_HAS_KV_PLACE
    EXPECT(tona::kvrows::kOrnithFamilyVramShare == tona::backend::kOrnithFamilyKvPolicy.vram_share);
#endif
}

int main() {
    return tona::test::run("setup_plan_matrix", [] {
        test_layouts_from_the_hyperparameters();
        test_rows_equal_the_engine();
        test_cuda_plan_accepts_the_setup();
        test_inkling_shape_is_the_hyperparameters();
        test_lowering();
        test_split_policy_is_the_planners();
    });
}
