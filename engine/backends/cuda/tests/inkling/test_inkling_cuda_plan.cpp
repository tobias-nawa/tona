// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for CUDA Inkling-2-Mini VRAM planner (ik_vram_plan.h): 24 GB / 16 GB full VRAM, 12 GB & 8 GB offload.
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>

#include "backends/cuda/kernels/inkling/ik_attn_tc_check.h"
#include "backends/cuda/models/inkling2/ik_draft_plan.h"
#include "backends/cuda/models/inkling2/ik_shape_check.h"
#include "backends/cuda/models/inkling2/ik_vram_plan.h"

namespace {

int fails = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++fails;
    }
}

constexpr int64_t kMiB = 1024ll * 1024ll;
constexpr int64_t kGiB = 1024ll * kMiB;

// Inkling-2-Mini IQ3_S geometry: ~1.5 GiB dense, ~9.5 GiB routed experts (128/layer), ~900 MiB state+work,
// 640 MiB DSpark, 18 KiB/pos global KV (8 global visits, int8 rows).
tona::cuda::IkVramBudget inkling_budget(double free_gib, double reserve_mib, int64_t wanted_ctx, bool dspark) {
    tona::cuda::IkVramBudget b{};
    b.free_vram = (int64_t)(free_gib * (double)kGiB);
    b.reserve = (int64_t)(reserve_mib * (double)kMiB);
    b.dense_weights = (int64_t)(1.50 * (double)kGiB);
    b.expert_weights = (int64_t)(9.50 * (double)kGiB);
    b.state_and_work = 900 * kMiB;
    b.drafter_vram = dspark ? 640 * kMiB : 0;
    b.kv_per_pos = int64_t(18) * 1024;  // int8 rows: 8 global visits x 2,304 B (kv_int8.h)
    b.wanted_ctx = wanted_ctx;
    b.native_ctx = 131072;
    b.n_expert = 128;
    b.n_layer = 24;
    b.loop_start = 6;
    b.loop_end = 18;
    b.loop_count = 3;
    return b;
}

void test_24gb_and_16gb_full_vram() {
    const auto p24 = tona::cuda::plan_ik_vram(inkling_budget(23.2, 512, 8192, true));
    expect(p24.vram_experts_per_layer == 128, "24 GB + DSpark keeps all 128/128 experts in VRAM");
    expect(p24.host_expert_bytes == 0, "24 GB + DSpark has 0 host expert bytes");
    expect(p24.max_ctx == 8192, "24 GB + DSpark keeps requested 8192 ctx");

    const auto p16 = tona::cuda::plan_ik_vram(inkling_budget(15.2, 512, 8192, true));
    expect(p16.vram_experts_per_layer == 128, "16 GB + DSpark keeps all 128/128 experts in VRAM");
    expect(p16.host_expert_bytes == 0, "16 GB + DSpark has 0 host expert bytes");
    expect(p16.max_ctx == 8192, "16 GB + DSpark keeps requested 8192 ctx");

    const auto p24_auto = tona::cuda::plan_ik_vram(inkling_budget(23.2, 512, 0, false));
    expect(p24_auto.vram_experts_per_layer == 128 && p24_auto.max_ctx > 8192,
           "24 GB auto ctx stays 100 % VRAM resident and expands ctx");
}

void test_12gb_offload_dspark() {
    const auto p = tona::cuda::plan_ik_vram(inkling_budget(11.4, 512, 8192, true));
    expect(p.max_ctx == 8192, "12 GB + DSpark keeps 8192 ctx");
    expect(p.vram_experts_per_layer >= 95 && p.vram_experts_per_layer < 128,
           "12 GB + DSpark places ~100-115 experts/layer in VRAM");
    expect(p.host_expert_bytes > 0, "12 GB + DSpark offloads remaining experts to host RAM");
    expect(p.vram_expert_bytes + p.host_expert_bytes == (int64_t)(9.50 * (double)kGiB),
           "12 GB expert byte split sums to total expert weights");
}

void test_8gb_offload_dspark() {
    const auto p = tona::cuda::plan_ik_vram(inkling_budget(7.5, 512, 8192, true));
    expect(p.max_ctx == 8192, "8 GB + DSpark keeps 8192 ctx");
    expect(p.vram_experts_per_layer >= 40 && p.vram_experts_per_layer < 80,
           "8 GB + DSpark places ~45-65 experts/layer in VRAM");
    expect(p.host_expert_bytes > 0, "8 GB + DSpark offloads remaining experts to host RAM");

    const auto p_huge = tona::cuda::plan_ik_vram(inkling_budget(7.5, 512, 131072, true));
    expect(p_huge.max_ctx < 131072 && p_huge.max_ctx >= 8192, "8 GB + 131K ctx caps KV so experts keep VRAM slots");
    expect(p_huge.vram_experts_per_layer >= 30, "8 GB + huge ctx retains >= 30 experts/layer in VRAM");
}

void test_insufficient_vram_throws() {
    bool threw = false;
    try {
        (void)tona::cuda::plan_ik_vram(inkling_budget(2.5, 512, 4096, true));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    expect(threw, "2.5 GB VRAM throws clean runtime_error when dense weights + state do not fit");

    bool threw_kv = false;
    try {
        auto b = inkling_budget(4.0, 512, 4096, true);
        b.free_vram = b.reserve + b.dense_weights + b.state_and_work + b.drafter_vram + 1024;
        (void)tona::cuda::plan_ik_vram(b);
    } catch (const std::runtime_error&) {
        threw_kv = true;
    }
    expect(threw_kv, "VRAM with < 2048 tokens of KV room throws clean runtime_error");
}

void test_host_offload_guards() {
    auto b_ok = inkling_budget(7.5, 512, 8192, true);
    b_ok.free_host_ram = 12 * kGiB;
    const auto p = tona::cuda::plan_ik_vram(b_ok);
    expect(p.host_expert_bytes > 0 && p.host_expert_bytes <= b_ok.free_host_ram,
           "8 GB + 12 GiB free host RAM succeeds");

    bool threw_ram = false;
    try {
        auto b_low = inkling_budget(7.5, 512, 8192, true);
        b_low.free_host_ram = 1 * kGiB;
        (void)tona::cuda::plan_ik_vram(b_low);
    } catch (const std::runtime_error&) {
        threw_ram = true;
    }
    expect(threw_ram, "8 GB with insufficient host RAM throws actionable error");

    bool threw_map = false;
    try {
        auto b_nomap = inkling_budget(7.5, 512, 8192, true);
        b_nomap.can_map_host = false;
        (void)tona::cuda::plan_ik_vram(b_nomap);
    } catch (const std::runtime_error&) {
        threw_map = true;
    }
    expect(threw_map, "offload on GPU without mapped host memory throws actionable error");
}

void test_loop_core_first_placement() {
    // 12 GB + DSpark: all 12 core layers [6..17] fill 128/128 in VRAM first; remainder spills from prelude/coda.
    const auto p12 = tona::cuda::plan_ik_vram(inkling_budget(11.4, 512, 8192, true));
    expect(p12.vram_experts_by_layer.size() == 24, "12 GB plan returns 24 per-layer expert counts");
    for (int l = 6; l < 18; ++l)
        expect(p12.vram_experts_by_layer[(size_t)l] == 128, "12 GB keeps looped core layer 128/128 in VRAM");
    expect(p12.vram_experts_by_layer[0] > 0 && p12.vram_experts_by_layer[0] < 128,
           "12 GB partially offloads prelude/coda layers");

    // 8 GB + DSpark: ~4.5 GiB expert room goes into core layers [6..17] (~110+/128), prelude/coda fully in host RAM.
    const auto p8 = tona::cuda::plan_ik_vram(inkling_budget(7.5, 512, 8192, true));
    expect(p8.vram_experts_by_layer.size() == 24, "8 GB plan returns 24 per-layer expert counts");
    for (int l = 6; l < 18; ++l)
        expect(p8.vram_experts_by_layer[(size_t)l] >= 95, "8 GB concentrates >= 95/128 experts in looped core layers");
    for (int l = 0; l < 6; ++l)
        expect(p8.vram_experts_by_layer[(size_t)l] == 0, "8 GB spills prelude layers first before touching core");
    for (int l = 18; l < 24; ++l)
        expect(p8.vram_experts_by_layer[(size_t)l] == 0, "8 GB spills coda layers first before touching core");

    // Mixed-bpw GSQ-RCO test: heavier core layers (450 MiB each) vs lighter prelude/coda (360 MiB each) must never
    // exceed the remaining VRAM budget.
    auto bm = inkling_budget(7.5, 512, 8192, true);
    bm.layer_expert_bytes.resize(24);
    int64_t total_m = 0;
    for (int l = 0; l < 24; ++l) {
        bm.layer_expert_bytes[(size_t)l] = (l >= 6 && l < 18 ? 450 : 360) * kMiB;
        total_m += bm.layer_expert_bytes[(size_t)l];
    }
    bm.expert_weights = total_m;
    const auto pm = tona::cuda::plan_ik_vram(bm);
    const int64_t room_m =
        bm.free_vram - bm.reserve - bm.dense_weights - bm.state_and_work - bm.drafter_vram - pm.max_ctx * bm.kv_per_pos;
    expect(pm.vram_expert_bytes <= room_m, "mixed-bpw core-first placement never exceeds VRAM expert room");
    // bytes left after the core (less than one core expert) may buy one lighter outer expert; no more than that
    expect(pm.vram_experts_by_layer[6] > 90 && pm.vram_experts_by_layer[0] <= 1,
           "mixed-bpw 8 GB fills heavier core layers first while staying inside budget");
}

void test_prefill_step_chunk() {
    expect(tona::cuda::ik_prefill_step_chunk(512, false, false) == 512, "normal prefill keeps wide chunk");
    expect(tona::cuda::ik_prefill_step_chunk(2048, false, false) == 2048, "resident prefill keeps wide chunk");
    expect(tona::cuda::ik_prefill_step_chunk(512, false, true) == 8,
           "deterministic prefill without NLL uses narrow pass stride");
    expect(tona::cuda::ik_prefill_step_chunk(512, true, false) == 128, "NLL prefill uses 128-token stride");
    expect(tona::cuda::ik_prefill_step_chunk(512, true, true) == 128,
           "deterministic NLL prefill keeps wide kernel under test");
}

void test_drafter_core_residency_guard() {
    // 8 GB: DSpark evicts looped core experts (< 128/128), so the guard skips DSpark to protect core residency.
    const auto b8w = inkling_budget(7.5, 512, 16384, true);
    const auto b8n = inkling_budget(7.5, 512, 16384, false);
    const auto p8w = tona::cuda::plan_ik_vram(b8w);
    const auto p8n = tona::cuda::plan_ik_vram(b8n);
    expect(tona::cuda::ik_should_skip_drafter(b8w, p8w, p8n),
           "8 GB skips DSpark when drafter evicts looped core experts");

    // 12 GB: looped core stays 128/128 even with DSpark, so DSpark remains enabled.
    const auto b12w = inkling_budget(11.5, 512, 16384, true);
    const auto b12n = inkling_budget(11.5, 512, 16384, false);
    expect(!tona::cuda::ik_should_skip_drafter(b12w, tona::cuda::plan_ik_vram(b12w), tona::cuda::plan_ik_vram(b12n)),
           "12 GB keeps DSpark when looped core stays 128/128 resident");

    // 16 GB: 100 % resident with DSpark, so DSpark remains enabled.
    const auto b16w = inkling_budget(15.5, 512, 16384, true);
    const auto b16n = inkling_budget(15.5, 512, 16384, false);
    expect(!tona::cuda::ik_should_skip_drafter(b16w, tona::cuda::plan_ik_vram(b16w), tona::cuda::plan_ik_vram(b16n)),
           "16 GB resident keeps DSpark");
}

template <class Fn>
bool throws_runtime(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

tona::Inkling2Hparams stock_ik_hp() {
    tona::Inkling2Hparams h{};
    h.n_layer = 24;
    h.d = 2304;
    h.vocab = 201024;
    h.vocab_real = 200058;
    h.n_head = 24;
    h.n_head_kv = 8;
    h.head_dim = 128;
    h.conv = 4;
    h.rel = 16;
    h.n_expert = 128;
    h.n_used = 8;
    h.expert_ff = 1152;
    h.res_block = 6;
    h.loop_start = 6;
    h.loop_end = 18;
    h.loop_count = 3;
    return h;
}

void test_ik_shape_validation() {
    const auto base = stock_ik_hp();
    tona::cuda::ik_check_shapes(base);

    auto h = base;
    h.d = 2305;
    expect(throws_runtime([&] { tona::cuda::ik_check_shapes(h); }), "CUDA inkling2 rejects d > 2304");

    h = base;
    h.vocab_real = h.vocab + 1;
    expect(throws_runtime([&] { tona::cuda::ik_check_shapes(h); }), "CUDA inkling2 rejects vocab_real > vocab");

    h = base;
    h.n_head_kv = 0;
    expect(throws_runtime([&] { tona::cuda::ik_check_shapes(h); }), "CUDA inkling2 rejects n_head_kv == 0");

    h = base;
    h.head_dim = 64;
    expect(throws_runtime([&] { tona::cuda::ik_check_shapes(h); }), "CUDA inkling2 rejects head_dim != 128");

    h = base;
    h.conv = 9;
    expect(throws_runtime([&] { tona::cuda::ik_check_shapes(h); }), "CUDA inkling2 rejects conv > 8");

    h = base;
    h.rel = 33;
    expect(throws_runtime([&] { tona::cuda::ik_check_shapes(h); }), "CUDA inkling2 rejects rel > 32");

    h = base;
    h.n_expert = 129;
    expect(throws_runtime([&] { tona::cuda::ik_check_shapes(h); }), "CUDA inkling2 rejects n_expert > 128");

    h = base;
    h.n_used = 9;
    expect(throws_runtime([&] { tona::cuda::ik_check_shapes(h); }), "CUDA inkling2 rejects n_used > 8");

    h = base;
    h.expert_ff = 30;
    expect(throws_runtime([&] { tona::cuda::ik_check_shapes(h); }), "CUDA inkling2 rejects expert_ff % 32 != 0");

    h = base;
    h.res_block = 0;
    expect(throws_runtime([&] { tona::cuda::ik_check_shapes(h); }), "CUDA inkling2 rejects res_block == 0");

    h = base;
    h.res_block = 2;
    expect(throws_runtime([&] { tona::cuda::ik_check_shapes(h); }), "CUDA inkling2 rejects max_blocks + 1 > 9");

    h = base;
    h.loop_count = 0;
    expect(throws_runtime([&] { tona::cuda::ik_check_shapes(h); }), "CUDA inkling2 rejects loop_count == 0");
}

void test_ik_tc_attention_shape_guard() {
    using tona::cuda::ik_attention_tc_shape_ok;
    // Valid groups 1..4 with head_dim == 128 and rel == 16.
    expect(ik_attention_tc_shape_ok(4, 4, 128, 16), "TC attn accepts group 1 (128, 16)");
    expect(ik_attention_tc_shape_ok(8, 4, 128, 16), "TC attn accepts group 2 (128, 16)");
    expect(ik_attention_tc_shape_ok(12, 4, 128, 16), "TC attn accepts group 3 (128, 16)");
    expect(ik_attention_tc_shape_ok(16, 4, 128, 16), "TC attn accepts group 4 (128, 16)");

    // Rejects head_dim != 128 and rel != 16 (hardcoded in k_ik_attn_tc).
    expect(!ik_attention_tc_shape_ok(12, 4, 64, 16), "TC attn rejects head_dim == 64");
    expect(!ik_attention_tc_shape_ok(12, 4, 256, 16), "TC attn rejects head_dim == 256");
    expect(!ik_attention_tc_shape_ok(12, 4, 0, 16), "TC attn rejects head_dim == 0");
    expect(!ik_attention_tc_shape_ok(12, 4, 128, 8), "TC attn rejects rel == 8");
    expect(!ik_attention_tc_shape_ok(12, 4, 128, 32), "TC attn rejects rel == 32");
    expect(!ik_attention_tc_shape_ok(12, 4, 128, 0), "TC attn rejects rel == 0");

    // Rejects invalid head counts and groups > 4.
    expect(!ik_attention_tc_shape_ok(12, 0, 128, 16), "TC attn rejects n_head_kv == 0");
    expect(!ik_attention_tc_shape_ok(0, 4, 128, 16), "TC attn rejects n_head == 0");
    expect(!ik_attention_tc_shape_ok(12, -4, 128, 16), "TC attn rejects negative n_head_kv");
    expect(!ik_attention_tc_shape_ok(10, 4, 128, 16), "TC attn rejects non-divisible n_head % n_head_kv");
    expect(!ik_attention_tc_shape_ok(20, 4, 128, 16), "TC attn rejects group 5 > kIkTcMaxGroup");
}

void test_ik_dspark_swa_and_pattern() {
    using tona::GgufArray;
    using tona::GgufValue;
    using tona::cuda::ik_dspark_swa_pattern;
    using tona::cuda::ik_dspark_swa_span;
    using tona::cuda::ik_dspark_swa_start;

    // SWA boundary: at pos == swa, context is [1..swa), span == swa - 1 (matches HIP/Metal/CPU).
    expect(ik_dspark_swa_start(0, 128) == 0 && ik_dspark_swa_span(0, 128) == 0, "SWA pos 0");
    expect(ik_dspark_swa_start(127, 128) == 0 && ik_dspark_swa_span(127, 128) == 127, "SWA pos swa-1");
    expect(ik_dspark_swa_start(128, 128) == 1 && ik_dspark_swa_span(128, 128) == 127, "SWA pos == swa");
    expect(ik_dspark_swa_start(500, 128) == 373 && ik_dspark_swa_span(500, 128) == 127, "SWA pos > swa");
    expect(ik_dspark_swa_start(500, 0) == 0 && ik_dspark_swa_span(500, 0) == 500, "SWA disabled");

    const std::string key = "dflash.attention.sliding_window_pattern";
    std::map<std::string, GgufValue> kv;
    expect(ik_dspark_swa_pattern(kv, 0, 128).empty(), "n_layer <= 0 returns empty");
    // Missing key with swa > 0 and 3 layers defaults to {true, false, true} (l != 1).
    const auto def3 = ik_dspark_swa_pattern(kv, 3, 128);
    expect(def3 == std::vector<bool>({true, false, true}), "default 3-layer SWA pattern");
    expect(ik_dspark_swa_pattern(kv, 3, 0) == std::vector<bool>({false, false, false}), "missing key with swa=0");
    expect(ik_dspark_swa_pattern(kv, 4, 128) == std::vector<bool>({false, false, false, false}),
           "missing key with n_layer != 3");

    // Bool array.
    kv[key] = GgufValue{GgufArray{GgufValue{false}, GgufValue{true}, GgufValue{false}}};
    expect(ik_dspark_swa_pattern(kv, 3, 128) == std::vector<bool>({false, true, false}), "bool pattern");

    // Signed integer array (int32/int64 decode as int64_t in GgufValue).
    kv[key] = GgufValue{GgufArray{GgufValue{int64_t{1}}, GgufValue{int64_t{0}}, GgufValue{int64_t{2}}}};
    expect(ik_dspark_swa_pattern(kv, 3, 128) == std::vector<bool>({true, false, true}), "int64 pattern");

    // Unsigned integer array (uint32/uint64 decode as uint64_t in GgufValue).
    kv[key] = GgufValue{GgufArray{GgufValue{uint64_t{0}}, GgufValue{uint64_t{1}}, GgufValue{uint64_t{1}}}};
    expect(ik_dspark_swa_pattern(kv, 3, 128) == std::vector<bool>({false, true, true}), "uint64 pattern");

    // Non-array value falls back to all false without crashing.
    kv[key] = GgufValue{std::string("ignored")};
    expect(ik_dspark_swa_pattern(kv, 3, 128) == std::vector<bool>({false, false, false}), "non-array pattern");
}

void test_ik_dspark_swa_bounds() {
    using tona::cuda::ik_check_dspark_swa;
    constexpr int32_t kMaxSwa = std::numeric_limits<int32_t>::max() - 16;

    expect(ik_check_dspark_swa(0) == 0, "DSpark SWA accepts 0 when pattern disabled");
    expect(ik_check_dspark_swa(1, true) == 1, "DSpark SWA accepts 1 when pattern enabled");
    expect(ik_check_dspark_swa(128, true) == 128, "DSpark SWA accepts 128");
    expect(ik_check_dspark_swa(static_cast<uint64_t>(kMaxSwa)) == kMaxSwa, "DSpark SWA accepts INT32_MAX - 16");
    expect(ik_check_dspark_swa(static_cast<uint64_t>(kMaxSwa), true) == kMaxSwa,
           "DSpark SWA accepts INT32_MAX - 16 when pattern enabled");

    expect(throws_runtime([] { (void)ik_check_dspark_swa(0x7FFFFFF0u); }),
           "DSpark SWA rejects INT32_MAX - 15 (L.ring overflow)");
    expect(throws_runtime([] { (void)ik_check_dspark_swa(0x7FFFFFF0u, true); }),
           "DSpark SWA rejects INT32_MAX - 15 when pattern enabled");
    expect(throws_runtime([] { (void)ik_check_dspark_swa(0xFFFFFFFFu); }), "DSpark SWA rejects UINT32_MAX");
    expect(throws_runtime([] { (void)ik_check_dspark_swa(uint64_t{1} << 32); }), "DSpark SWA rejects 2^32");
    expect(throws_runtime([] { (void)ik_check_dspark_swa(0, true); }),
           "DSpark SWA rejects 0 when SWA pattern is enabled");
}

void test_ik_gemm_shape_ok() {
    using tona::cuda::ik_gemm_shape_ok;
    expect(ik_gemm_shape_ok(64, 2), "ik_gemm accepts k=64, out_rows=2");
    expect(ik_gemm_shape_ok(128, 64), "ik_gemm accepts k=128, out_rows=64");
    expect(ik_gemm_shape_ok(2304, 1152), "ik_gemm accepts stock Inkling-2 dims");

    expect(!ik_gemm_shape_ok(0, 64), "ik_gemm rejects k=0");
    expect(!ik_gemm_shape_ok(-64, 64), "ik_gemm rejects negative k");
    expect(!ik_gemm_shape_ok(32, 64), "ik_gemm rejects k=32 (not multiple of 64)");
    expect(!ik_gemm_shape_ok(96, 64), "ik_gemm rejects k=96 (not multiple of 64)");
    expect(!ik_gemm_shape_ok(64, 0), "ik_gemm rejects out_rows=0");
    expect(!ik_gemm_shape_ok(64, -2), "ik_gemm rejects negative out_rows");
    expect(!ik_gemm_shape_ok(64, 1), "ik_gemm rejects odd out_rows=1");
    expect(!ik_gemm_shape_ok(128, 63), "ik_gemm rejects odd out_rows=63");
    expect(!ik_gemm_shape_ok(32, 1), "ik_gemm rejects k=32 and odd out_rows");
}

void test_ik_expert_dispatch_predicates() {
    using tona::cuda::ik_down_act_mode;
    using tona::cuda::ik_experts_use_gemm;
    using tona::cuda::ik_gemm_supported;
    using tona::cuda::ik_type_needs_q8;
    using tona::cuda::IkExpertActMode;

    // Float types (F32=0, F16=1, BF16=30) never use Q8 or fused int8-dequant GEMM.
    for (uint32_t ft : {0u, 1u, 30u}) {
        expect(!ik_type_needs_q8(ft), "float weight type does not need Q8");
        expect(!ik_gemm_supported(ft), "float weight type is not ik_gemm supported");
        expect(!ik_experts_use_gemm(ft, 1152, 2304), "float expert falls back to matvec");
        expect(ik_down_act_mode(false, ft, 1152, 2304) == IkExpertActMode::Float, "narrow float down uses Float SITU");
        expect(ik_down_act_mode(true, ft, 1152, 2304) == IkExpertActMode::Float, "wide float down uses Float SITU");
        expect(ik_down_act_mode(true, ft, 32, 63) == IkExpertActMode::Float, "unaligned float down uses Float SITU");
    }

    // Supported quantized GEMM types (Q8_0=8, Q4_K=12, Q6_K=14, IQ3_S=21, NVFP4=40, MXFP4=42).
    for (uint32_t qt : {8u, 12u, 14u, 21u, 40u, 42u}) {
        expect(ik_type_needs_q8(qt), "quantized weight type needs Q8 on matvec");
        expect(ik_gemm_supported(qt), "quantized weight type is ik_gemm supported");
        expect(ik_experts_use_gemm(qt, 1152, 2304), "aligned quantized expert uses GEMM");
        expect(!ik_experts_use_gemm(qt, 32, 2304), "k=32 quantized expert falls back to matvec");
        expect(!ik_experts_use_gemm(qt, 1152, 63), "odd out_rows quantized expert falls back to matvec");
        expect(ik_down_act_mode(false, qt, 1152, 2304) == IkExpertActMode::Q8, "narrow quantized down uses Q8 SITU");
        expect(ik_down_act_mode(true, qt, 1152, 2304) == IkExpertActMode::Half, "wide aligned down uses Half SITU");
        expect(ik_down_act_mode(true, qt, 32, 2304) == IkExpertActMode::Q8, "wide k=32 down falls back to Q8 SITU");
        expect(ik_down_act_mode(true, qt, 64, 63) == IkExpertActMode::Q8, "wide odd-d down falls back to Q8 SITU");
    }

    // Quantized type outside ik_gemm_supported (e.g. Q4_0=2) falls back to Q8 matvec even on wide aligned shapes.
    expect(ik_type_needs_q8(2u), "unsupported quant type needs Q8");
    expect(!ik_gemm_supported(2u), "Q4_0 is not ik_gemm supported");
    expect(!ik_experts_use_gemm(2u, 1152, 2304), "unsupported quant expert falls back to matvec");
    expect(ik_down_act_mode(true, 2u, 1152, 2304) == IkExpertActMode::Q8, "wide unsupported quant down uses Q8 SITU");
}

void test_ik_target_layers_validation() {
    using tona::cuda::ik_check_target_layers;
    auto throws = [](auto&& fn) {
        try {
            fn();
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };
    ik_check_target_layers({0, 4, 8, 12}, 12);
    ik_check_target_layers({12, 0, 5, 11}, 12);
    expect(throws([] { ik_check_target_layers({0, 1, 2, 3}, 0); }), "zero n_visits throws");
    expect(throws([] { ik_check_target_layers({}, 12); }), "empty target_layers throws");
    expect(throws([] { ik_check_target_layers({0, 4, 8}, 12); }), "too few target_layers throws");
    expect(throws([] { ik_check_target_layers({0, 2, 4, 8, 12}, 12); }), "too many target_layers throws");
    expect(throws([] { ik_check_target_layers({-1, 0, 4, 8}, 12); }), "negative target_layer throws");
    expect(throws([] { ik_check_target_layers({0, 4, 8, 13}, 12); }), "target_layer > n_visits throws");
    expect(throws([] { ik_check_target_layers({0, 4, 4, 12}, 12); }), "duplicate target_layer throws");
}

void test_ik_ctl_wide_shape_ok() {
    using tona::cuda::ik_ctl_wide_shape_ok;
    using tona::cuda::ik_rowgemm_supported;
    expect(ik_rowgemm_supported(64) && ik_rowgemm_supported(2304), "ik_rowgemm accepts positive multiples of 64");
    expect(!ik_rowgemm_supported(0) && !ik_rowgemm_supported(-64) && !ik_rowgemm_supported(32),
           "ik_rowgemm rejects non-positive and non-64-aligned d");
    for (int d : {32, 64, 2304}) {
        expect(ik_ctl_wide_shape_ok(d, 64), "wide ctl accepts d % 32 == 0 with rank = 64");
        expect(!ik_ctl_wide_shape_ok(d, 32), "wide ctl rejects rank = 32");
        expect(!ik_ctl_wide_shape_ok(d, 0), "wide ctl rejects rank = 0");
        expect(!ik_ctl_wide_shape_ok(d, -64), "wide ctl rejects negative rank");
    }
    for (int d : {0, -32, 16, 33, 48, std::numeric_limits<int>::max()}) {
        expect(!ik_ctl_wide_shape_ok(d, 64), "wide ctl rejects unaligned or invalid d with rank = 64");
        expect(!ik_ctl_wide_shape_ok(d, 32), "wide ctl rejects unaligned d with rank = 32");
        expect(!ik_ctl_wide_shape_ok(d, 0), "wide ctl rejects unaligned d with rank = 0");
    }
}

}  // namespace

int main() {
    try {
        test_24gb_and_16gb_full_vram();
        test_12gb_offload_dspark();
        test_8gb_offload_dspark();
        test_insufficient_vram_throws();
        test_host_offload_guards();
        test_loop_core_first_placement();
        test_prefill_step_chunk();
        test_drafter_core_residency_guard();
        test_ik_shape_validation();
        test_ik_tc_attention_shape_guard();
        test_ik_dspark_swa_and_pattern();
        test_ik_dspark_swa_bounds();
        test_ik_gemm_shape_ok();
        test_ik_expert_dispatch_predicates();
        test_ik_target_layers_validation();
        test_ik_ctl_wide_shape_ok();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_inkling_cuda_plan: unexpected exception: %s\n", e.what());
        return 1;
    }
    if (fails) {
        std::fprintf(stderr, "test_inkling_cuda_plan: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("test_inkling_cuda_plan: all ok\n");
    return 0;
}
