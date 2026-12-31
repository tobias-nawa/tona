// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The setup's context plan (installer/core/setup/kv_plan.cpp) against the planners of the engine, on cards of 8 to 32
// GB and 1 to 4 agents: what the setup recommends must start (#1638).
//   rows      the KV rows of core/memory/kv_rows.h equal what the engine computes from its own hparams
//   cuda      the split planner inside the lowering (Ornith geometry) accepts the setup's context and agents with the
//             experts' minimum slots
//   inkling   models/inkling/vram_plan.h plan_vram keeps the setup's context (its offload branch, 25 % cap)
//   lowering  plan_lowering_ctx lowers a request that does not fit to one that does, and leaves a fitting one alone
// The dense numbers of the engine side are the Ornith geometry of test_cuda_plan.cpp; the installer's memory table is
// the more cautious of the two, so the engine accepts with room. Source files of the installer are compiled in.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "backends/cuda/cache_rule/ornith_cache.h"
#include "backends/cuda/cache_rule/ornith_price.h"
#include "backends/cuda/cache_rule/start_terms.h"
#include "backends/cuda/ctx_fit.h"
#include "backends/cuda/kv_plan.h"
#include "backends/cuda/models/inkling2/ik_geometry.h"
#include "backends/cuda/models/kolibri1/plan.h"
#include "backends/cuda/models/nemotron_h/nh_plan.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "backends/cuda/plan.h"
#include "core/context_plan.h"
#include "core/memory/kv_rows.h"
#include "core/model_memory.h"
#include "core/setup/inkling_geometry.h"
#include "core/setup/kv_plan.h"
#include "core/setup/ornith_geometry.h"
#include "core/setup/ornith_plan.h"
#include "core/setup/q4_rule.h"
#include "models/inkling/inkling2_loop.h"
#include "models/inkling/vram_plan.h"
#include "models/ministral3/kv_format.h"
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
    s.vram_total_gb = card_gb * kMemoryOfCard;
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
    // the default format of the CUDA cache is int8 (kKvInt8Default): 10 attention layers of 1,152 bytes
    const SeqLayout l = compute_seq_layout(ornith_hp(), kKvInt8Default);
    EXPECT(static_cast<int64_t>(l.kv_row()) == kv::model_of(kOrnith).cuda.pos_bytes);
    EXPECT(kv::model_of(kOrnith).cuda.pos_bytes == int64_t{10} * 1152);
    EXPECT(static_cast<int64_t>(compute_seq_layout(ornith_hp(), false).kv_row()) ==
           int64_t{10} * 2048);  // TONA_KV_FORMAT=f16
    // the MTP head's layer follows the format of the trunk (MtpSlots allocates kv_k_one and kv_v_one per position)
    EXPECT(kv::model_of(kOrnith).cuda.drafter_vram_bytes == static_cast<int64_t>(l.kv_k_one() + l.kv_v_one()));
}

// Bytes per position of every row of the table against the layout function of the engine that owns the model. The
// check runs over kModels itself: a model added to the table without a line here fails, it is never skipped (#1641).
// `kv` is the cache the table counts per position (split or RAM-backed rows included), `pools` the bytes that live in
// graphics memory only (the indexer pools).
struct EngineRow {
    int64_t kv = -1, drafter = 0, pools = 0, drafter_pool = 0;
};

EngineRow engine_row_of(const std::string_view id) {
    EngineRow r;
    constexpr int64_t kProbe = 1 << 16;  // positions apart; the pool of a block is the slope, not the +1 block
    const auto q4 = [&](uint32_t n_layer, bool mtp) {
        tona::Hparams h;  // Qwen4 and the Coder: interval 4, 2 KV heads of 256, indexer of 128 values per 4 positions
        h.n_layer = n_layer, h.full_attn_interval = 4, h.n_head_kv = 2, h.head_dim = 256;
        h.idx_dim = 128, h.idx_block = 4;
        const Q4SeqLayout sl = compute_q4_seq_layout(h, kKvInt8Default);
        r.kv = static_cast<int64_t>(sl.kv_row());
        r.drafter = mtp ? static_cast<int64_t>(sl.kv_k_one() + sl.kv_v_one()) : 0;  // the head follows the trunk
        const int64_t main = static_cast<int64_t>(sl.idx_pool_bytes(2 * kProbe, h.idx_block, h.idx_dim)) -
                             static_cast<int64_t>(sl.idx_pool_bytes(kProbe, h.idx_block, h.idx_dim));
        const int64_t mtp_pool = kv::indexer_pool_total(2 * kProbe, h.idx_block, h.idx_dim) -
                                 kv::indexer_pool_total(kProbe, h.idx_block, h.idx_dim);
        r.pools = main / kProbe;
        r.drafter_pool = mtp ? mtp_pool / kProbe : 0;
    };
    if (id == kOrnith) {
        const SeqLayout l = compute_seq_layout(ornith_hp(), kKvInt8Default);
        r.kv = static_cast<int64_t>(l.kv_row()), r.drafter = static_cast<int64_t>(l.kv_k_one() + l.kv_v_one());
    } else if (id == "qwen4-35b-a3b") {
        q4(40, true);
    } else if (id == "coder-iq1_m") {
        q4(48, true);
    } else if (id == "nemotron-bolt-74b-a9b-24gb") {
        tona::NemotronHparams h;
        h.head_dim = 128;
        std::vector<tona::NemotronLayer> layers(88);
        for (int l : {7, 16, 25, 36, 47, 58, 69, 78})
            layers[(size_t)l].kind = tona::BoltBlockKind::Attention, layers[(size_t)l].n_kv = 2;
        r.kv = static_cast<int64_t>(compute_nh_seq_layout(h, layers, kKvInt8Default).kv_row_bytes);
    } else if (id == "inkling-2-mini-iq3_s") {
        tona::Inkling2Hparams h;
        h.n_layer = 24, h.n_head_kv = 8, h.head_dim = 128, h.loop_start = 6, h.loop_end = 18, h.loop_count = 3;
        h.local.assign(24, true);
        for (int l : {5, 11, 17, 23}) h.local[(size_t)l] = false;
        r.kv =
            tona::inkling::kv_bytes_per_position(h, tona::inkling::kv_format_for(h, tona::inkling::KvPlatform::Cuda)),
        r.drafter = static_cast<int64_t>(ik_drafter_kv_row_bytes(h));
    } else if (id == "ministral-3-14b") {
        tona::Mistral3Hparams h;
        h.n_layer = 40, h.n_head_kv = 8, h.head_dim = 128;
        r.kv = tona::ministral3::kv_bytes_per_position(h, tona::ministral3::kKvDefaultCuda);
    } else if (id.starts_with("bienenelfe")) {
        tona::Kolibri1Hparams h;
        h.n_layer = 8, h.n_head_kv = 4, h.head_dim = 128, h.window = 513, h.pool_block = 16;
        h.is_window = {1, 1, 1, 1, 0, 0, 0, 0};
        h.kv_source = {0, 1, 2, 3, 4, 5, 6, 7};
        r.kv = static_cast<int64_t>(kolibri::compute_kolibri_seq_layout(h, kProbe).kv_row_bytes);
    }
    return r;
}

void test_every_row_equals_its_engine() {
    for (const kv::Model& m : kv::kModels) {
        const EngineRow e = engine_row_of(m.id);
        EXPECT(e.kv >= 0);  // a model without a comparer above fails here
        EXPECT(m.cuda.pos_bytes == e.kv);
        // the drafter's K and V and its pool, wherever the table counts them (RAM side or card only)
        EXPECT(m.cuda.drafter_bytes + m.cuda.drafter_vram_bytes == e.drafter + e.drafter_pool);
        EXPECT(m.cuda.vram_only_bytes == e.pools);
        // HIP runs the same qwen4exp pools in graphics memory (backends/hip/runtime/mega_build_bufs.cpp
        // alloc_idx_pool through alloc_kv_vram_buf, for every attention layer and the MTP layer)
        EXPECT(m.hip.vram_only_bytes == e.pools);
        // The drafter of the family rows on HIP: the int8 layer row of the engine (qwen4exp/qwen35moe setup_kv, K and V
        // with a scale per 32 values), in VRAM for qwen35moe (the Ornith) and in RAM for qwen4exp, plus the pool
        if (e.drafter > 0 && m.id != "inkling-2-mini-iq3_s") {
            const int64_t hip_layer = int64_t{m.layout.n_kv} * 2 * m.layout.head_dim +
                                      int64_t{m.layout.n_kv} * 2 * (m.layout.head_dim / 32) * 4;
            EXPECT(m.hip.drafter_bytes + m.hip.drafter_vram_bytes == hip_layer + e.drafter_pool);
            EXPECT((m.hip.drafter_vram_bytes > e.drafter_pool) == (m.id == kOrnith));
        } else {
            EXPECT(m.hip.drafter_vram_bytes == e.drafter_pool);
        }
        EXPECT(m.metal.vram_only_bytes == 0);  // unified memory: the pools are inside pos_bytes already
    }
}

// The planner of the backend (the split inside the lowering, as backends/cuda/models/qwen35moe/backend.cu composes
// them) accepts every setup: the cache is a VRAM head plus pinned RAM, the experts keep their minimum slots
void test_cuda_plan_accepts_the_setup() {
    const tona::Qwen35Hparams hp = ornith_hp();
    const SeqLayout sl = compute_seq_layout(hp, kKvInt8Default);
    const tona::WeightPlan wp = ornith_weights();
    for (double card : {8.0, 12.0, 16.0, 24.0, 32.0})
        for (int want = 1; want <= 4; want++) {
            const in::Settings s = setup_of("cuda", kOrnith, card, want);
            if (s.vram_gb < in::model_memory_of(kOrnith).vram_min_gb(1) + 0.5)
                continue;  // no start at all: check() says so
            OffloadLimits lim = limits_of(s, card);
            const KvPlanOptions opt;
            const OffloadPlan op = plan_lowering_ctx(
                lim, [&](const OffloadLimits& l) { return plan_offload_vram_split(wp, hp, sl, l, opt); },
                [](const OffloadPlan& p) { return p.dense_fits; });
            EXPECT(op.dense_fits && lim.max_ctx == s.ctx);  // the setup's context is not lowered by the engine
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

// The lowering on the whole F16 cache (split off, TONA_KV_FORMAT=f16): 262,144 positions need 262144 * 20480 B =
// 5.4 GB for the cache alone and do not fit a 6 GB card next to the dense weights
void test_lowering() {
    const tona::Qwen35Hparams hp = ornith_hp();
    const SeqLayout sl = compute_seq_layout(hp, false);
    const tona::WeightPlan wp = ornith_weights();
    in::Settings s = setup_of("cuda", kOrnith, 6, 1);
    OffloadLimits lim = limits_of(s, 6);
    lim.max_ctx = 262144, lim.seqs = 1;
    KvPlanOptions off;
    off.mode = KvSplitMode::kOff, off.int8 = false;
    const auto plan = [&](const OffloadLimits& l) { return plan_offload_vram_split(wp, hp, sl, l, off); };
    EXPECT(!plan(lim).dense_fits);
    const OffloadPlan op = plan_lowering_ctx(lim, plan, [](const OffloadPlan& p) { return p.dense_fits; });
    EXPECT(op.dense_fits && lim.max_ctx < 262144 && lim.max_ctx >= kMinFitCtx && lim.max_ctx % kFitCtxGrain == 0);
    OffloadLimits more = lim;
    more.max_ctx += kFitCtxGrain * 2;
    EXPECT(!plan(more).dense_fits || more.max_ctx > 262144);
    OffloadLimits fits = limits_of(s, 6);
    fits.max_ctx = 16384, fits.seqs = 1;  // 16,384 * 20480 B = 0.3 GB
    plan_lowering_ctx(fits, plan, [](const OffloadPlan& p) { return p.dense_fits; });
    EXPECT(fits.max_ctx == 16384);
    OffloadLimits none = limits_of(s, 6);
    none.max_ctx = 262144, none.free_vram = 1 * kGiB, none.vram_cap_bytes = 0;
    const OffloadPlan nope = plan_lowering_ctx(none, plan, [](const OffloadPlan& p) { return p.dense_fits; });
    EXPECT(!nope.dense_fits && none.max_ctx == 262144);
}

// With the split the same request starts: 2 agents of 262,144 int8 positions are 2 * 262144 * 11520 B = 6.0 GB, which
// the 58 GiB of free RAM hold as pinned memory, and the VRAM head leaves the dense weights and the experts' slots
void test_split_keeps_the_request_the_lowering_would_cut() {
    const tona::Qwen35Hparams hp = ornith_hp();
    const SeqLayout sl = compute_seq_layout(hp, true);
    const tona::WeightPlan wp = ornith_weights();
    in::Settings s = setup_of("cuda", kOrnith, 12, 2);
    OffloadLimits lim = limits_of(s, 12);
    lim.max_ctx = 262144, lim.seqs = 2;
    const KvPlanOptions opt;
    const auto plan = [&](const OffloadLimits& l) { return plan_offload_vram_split(wp, hp, sl, l, opt); };
    const OffloadPlan op = plan_lowering_ctx(lim, plan, [](const OffloadPlan& p) { return p.dense_fits; });
    EXPECT(op.dense_fits && lim.max_ctx == 262144 && op.max_ctx == 262144);
    EXPECT(op.kv_pinned_bytes <= 2ull * 262144 * 11520);
}

// The text the setup shows for two agents is the case the engine's start log names, from the same function
void test_second_chat_case_agrees() {
    const tona::Qwen35Hparams hp = in::ornith_hparams();  // with the file's MTP head, as the start has it
    const SeqLayout sl = compute_seq_layout(hp, true);
    const tona::WeightPlan wp = in::ornith_weights();
    for (const int card : {8, 12, 16, 24}) {
        in::Settings s = setup_of("cuda", kOrnith, card, 2);
        s.seqs = 2;  // the default may be one agent where a second costs a short chat too much (lone_cost.h)
        const in::CardTerms t = in::card_terms(s, 2, s.ctx);
        OrnithCacheInput rule;
        rule.weights = &wp, rule.hp = &hp, rule.layout = &sl, rule.limits = t.limits;
        rule.step =
            ornith_step_shape(wp, hp, sl.kv_row(), t.device_bytes_per_s, t.read_bytes_per_s, t.copy_bytes_per_s);
        rule.curve = tona::qwen35moe::kOrnithMissCurve;
        OffloadLimits lim = t.limits;
        KvPlanOptions opt;
        ornith_apply(rule, s.ctx_auto, lim, opt);  // the start's rule before its reserve, as the setup's note does
        const auto plan = [&](const OffloadLimits& l) { return plan_offload_vram_split(wp, hp, sl, l, opt); };
        const auto c = choose_seq_step(lim, plan, nullptr, tona::kContextLossShare, false);
        const std::string note = in::ornith_second_chat_note("cuda", s);
        std::printf("card %d GB: engine \"%s\", setup \"%s\"\n", card, tona::backend::second_chat_text(c),
                    note.c_str());
        EXPECT(note.ends_with(tona::backend::second_chat_text(c)));
    }
}

}  // namespace

// The table puts the MTP layer's K and V of the Ornith on HIP in graphics memory (drafter_vram_bytes). That is what
// plan_kv_split does unless its budget cannot hold the layer. The budget is built as in backends/hip/runtime/
// mega_alloc.cpp: default_budget (128,000 cells of every main layer and the whole MTP layer, at most 13.5 % of what is
// free after the reserve), then keep_expert_minimum. The free memory is the card less the dense weights of the setup's
// memory profile, the reserve is engine_reserve_gb, and the minimum is the profile's slots of one pass. Cards from the
// smallest that starts the model to 32 GB: the MTP layer of one sequence (the plan is per sequence, mega_alloc.cpp
// passes no agent count) must stay in VRAM, at 81,920 positions as at the top context.
void test_hip_ornith_mtp_layer_stays_in_vram() {
#ifdef TONA_HAS_KV_PLACE
    using tona::backend::KvLayout;
    using tona::backend::KvSplit;
    const kv::Layout& lay = kv::model_of(kOrnith).layout;
    const int64_t row = int64_t{lay.n_kv} * 2 * lay.head_dim + int64_t{lay.n_kv} * 2 * (lay.head_dim / 32) * 4;
    for (const int64_t ctx : {int64_t{81920}, int64_t{262144}})
        for (double card : {8.0, 12.0, 16.0, 24.0, 32.0}) {
            in::Settings s;
            s.backend = "hip", s.model = kOrnith;
            s.vram_gb = std::floor((card * kMemoryOfCard - 1.0) * 10) / 10;
            const in::ModelMemoryProfile& mem = in::model_memory_of(s);
            if (s.vram_gb < mem.vram_min_gb(1) + 0.5) continue;  // the model does not start
            const auto free_b = static_cast<int64_t>((s.vram_gb - mem.vram_base_gb) * 1e9);
            const auto reserve = static_cast<int64_t>(in::engine_reserve_gb(s) * 1e9);
            const auto min_slot = static_cast<size_t>(mem.min_slots * mem.vram_slot_gb * 1e9);
            const KvLayout l{static_cast<size_t>(lay.layers), 1, ctx, static_cast<size_t>(row), 0};
            const size_t budget = KvSplit::keep_expert_minimum(
                KvSplit::default_budget(l, free_b, reserve, tona::backend::kOrnithFamilyKvPolicy), free_b, reserve,
                min_slot);
            const KvSplit p = KvSplit::plan(l, budget);
            EXPECT(!p.mtp_host);
            EXPECT(budget >= static_cast<size_t>(ctx) * static_cast<size_t>(row));  // room for the whole MTP layer
        }
#endif
}

void test_split_policy_is_the_planners() {
#ifdef TONA_HAS_KV_PLACE
    EXPECT(tona::kvrows::kOrnithFamilyVramShare == tona::backend::kOrnithFamilyKvPolicy.vram_share);
#endif
}

// The setup's number for the Ornith family on auto is what the engine's rule gives for the same card, or less: with the
// link the card reports (the setup's start value) and with a link the engine measured at least as high. The shape of
// the file is the one the engine takes from the hyperparameters.
void test_ornith_rule_setup_not_above_engine() {
    const tona::Qwen35Hparams hp = ornith_hp();
    const tona::Qwen35Hparams file = in::ornith_hparams();
    EXPECT(hp.n_layer == file.n_layer && hp.n_expert == file.n_expert && hp.n_expert_used == file.n_expert_used);
    EXPECT(hp.n_head_kv == file.n_head_kv && hp.head_dim == file.head_dim && hp.expert_ff == file.expert_ff);
    const tona::WeightPlan wp = in::ornith_weights();
    EXPECT(wp.experts == wp.expert_bytes * hp.n_layer * hp.n_expert);
    EXPECT(file.n_mtp == 1 && wp.mtp > 0);  // the file's head: the start has it as a variant of the rule
    const SeqLayout sl = compute_seq_layout(hp, kKvInt8Default);
    const tona::qwen35moe::MissCurve curve{{100, 0.40}, {160, 0.15}};  // made up: the logic, not the numbers
    for (const double card : {8.0, 12.0, 16.0, 24.0}) {
        for (const int agents : {1, 2}) {
            in::Settings s = setup_of("cuda", kOrnith, card, agents);
            s.ctx_auto = true;
            const int64_t shown = in::ornith_rule_ctx(s, agents, 262144, curve);
            for (const double measured_gbs : {10.0, 12.0}) {  // the start value of the setup, a faster link
                OrnithCacheInput eng;
                eng.weights = &wp, eng.hp = &file, eng.layout = &sl, eng.limits = limits_of(s, card);
                eng.limits.max_ctx = 262144, eng.limits.seqs = agents;
                // an idle card as the engine sees it: the driver's context taken, its own startup reserve
                eng.limits.free_vram =
                    static_cast<size_t>(card * static_cast<double>(kGiB)) - tona::backend::kCudaContextBytes;
                eng.limits.vram_cap_bytes = 0;
                eng.limits.reserve_vram = cuda_startup_reserve_bytes(
                    eng.limits.free_vram, static_cast<size_t>(card * static_cast<double>(kGiB)), false, false);
                eng.step = ornith_step_shape(wp, hp, sl.kv_row(), 448e9, measured_gbs * 1e9, measured_gbs * 1e9);
                eng.curve = curve;
                const size_t whole = eng.limits.free_vram;
                // the free memory is known within a range; the engine's walk covers every point below its own free
                // memory, so its answer never falls as the memory grows (test_moe_cache_models): the ends of the range
                // and its middle show the setup is never above it
                eng.limits.free_vram =
                    static_cast<size_t>(std::max(0.0, s.vram_gb * 1e9 - tona::backend::kCudaContextBytes));
                int64_t lowest = 1 << 30;
                const size_t from = eng.limits.free_vram;
                for (const size_t f : {from, from + (whole - from) / 2, whole}) {
                    OrnithCacheInput at = eng;
                    at.limits.free_vram = f;
                    at.limits.reserve_vram =
                        cuda_startup_reserve_bytes(f, static_cast<size_t>(card * kGiB), false, false);
                    const CacheChoiceInput head = ornith_head_choice(at);
                    const auto pick = ornith_has_head(at) ? choose_head_placement(head).placement : ornith_choose(at);
                    lowest = std::min<int64_t>(lowest, pick.ctx);
                    EXPECT(in::kv_shown_ctx(s, static_cast<int>(shown)) <= pick.ctx);  // shown rounded down, never more
                }
                std::printf("card %g agents %d link %g: setup %lld, lowest engine pick %lld (vram %.1f)\n", card,
                            agents, measured_gbs, (long long)shown, (long long)lowest, s.vram_gb);
            }
            EXPECT(shown <= 262144);
        }
    }
}

int main() {
    return tona::test::run("setup_plan_matrix", [] {
        test_layouts_from_the_hyperparameters();
        test_rows_equal_the_engine();
        test_every_row_equals_its_engine();
        test_cuda_plan_accepts_the_setup();
        test_inkling_shape_is_the_hyperparameters();
        test_lowering();
        test_split_keeps_the_request_the_lowering_would_cut();
        test_second_chat_case_agrees();
        test_hip_ornith_mtp_layer_stays_in_vram();
        test_split_policy_is_the_planners();
        test_ornith_rule_setup_not_above_engine();
    });
}
