// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for the CUDA Granite Docling V2 VRAM budget, geometry, Split-K, muP scaling, RoPE frequency,
// FP8 capability, and weight sizing formulas (500M and 2B presets across 8 GB, 16 GB, and 24 GB GPUs).
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "backends/cuda/models/granite_docling/plan.h"
#include "backends/cuda/models/ministral3/shape_check.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "backends/cuda/token_check.h"
#include "models/granite_docling/granite_docling.h"
#include "models/granite_docling/hparams.h"
#include "testing/test_support.h"

namespace gd = tona::cuda::granite_docling;

namespace {

using tona::test::GgufWriter;
using tona::test::TempDir;

constexpr size_t kGiB = 1024ULL * 1024 * 1024;
using SpecList = std::vector<std::pair<std::string, std::vector<uint64_t>>>;

void append_vision_specs(SpecList& specs, uint64_t d, uint64_t vd, uint64_t vff, uint64_t vscale) {
    specs.push_back({"v.patch_embd.weight", {2, 2, 3, vd}});
    specs.push_back({"v.patch_embd.bias", {vd}});
    specs.push_back({"v.position_embd.weight", {vd, 16}});
    specs.push_back({"v.blk.0.ln1.weight", {vd}});
    specs.push_back({"v.blk.0.ln1.bias", {vd}});
    specs.push_back({"v.blk.0.attn_q.weight", {vd, vd}});
    specs.push_back({"v.blk.0.attn_q.bias", {vd}});
    specs.push_back({"v.blk.0.attn_k.weight", {vd, vd}});
    specs.push_back({"v.blk.0.attn_k.bias", {vd}});
    specs.push_back({"v.blk.0.attn_v.weight", {vd, vd}});
    specs.push_back({"v.blk.0.attn_v.bias", {vd}});
    specs.push_back({"v.blk.0.attn_out.weight", {vd, vd}});
    specs.push_back({"v.blk.0.attn_out.bias", {vd}});
    specs.push_back({"v.blk.0.ln2.weight", {vd}});
    specs.push_back({"v.blk.0.ln2.bias", {vd}});
    specs.push_back({"v.blk.0.ffn_up.weight", {vd, vff}});
    specs.push_back({"v.blk.0.ffn_up.bias", {vff}});
    specs.push_back({"v.blk.0.ffn_down.weight", {vff, vd}});
    specs.push_back({"v.blk.0.ffn_down.bias", {vd}});
    specs.push_back({"v.post_ln.weight", {vd}});
    specs.push_back({"v.post_ln.bias", {vd}});
    specs.push_back({"v.conn.ln_in.weight", {vd}});
    specs.push_back({"v.conn.ln_in.bias", {vd}});
    specs.push_back({"v.conn.ln_mid.weight", {d}});
    specs.push_back({"v.conn.ln_mid.bias", {d}});
    specs.push_back({"v.conn.mlp_fc2.weight", {d, d}});
    specs.push_back({"v.conn.ln_out.weight", {d}});
    specs.push_back({"v.conn.ln_out.bias", {d}});
    const uint64_t md = vd * vscale * vscale;
    specs.push_back({"v.conn.coarse.proj.weight", {md, d}});
    specs.push_back({"v.conn.coarse.ds.0.ln.weight", {md}});
    specs.push_back({"v.conn.coarse.ds.0.ln.bias", {md}});
    specs.push_back({"v.conn.coarse.ds.0.fc1.weight", {md, d}});
    specs.push_back({"v.conn.coarse.ds.0.fc1.bias", {d}});
    specs.push_back({"v.conn.coarse.ds.0.fc2.weight", {d, d}});
    specs.push_back({"v.conn.coarse.ds.0.fc2.bias", {d}});
}

std::string build_synthetic_gguf(const TempDir& dir, const std::string& name, bool tied_output, bool with_vision) {
    constexpr uint64_t D = 32, FF = 64, NH = 4, NKV = 2, HD = 8, VOCAB = 48, LAYERS = 2;
    constexpr uint64_t VD = 8, VFF = 16, VSCALE = 4;
    SpecList specs;
    specs.push_back({"token_embd.weight", {D, VOCAB}});
    if (!tied_output) specs.push_back({"output.weight", {D, VOCAB}});
    specs.push_back({"output_norm.weight", {D}});
    for (uint64_t l = 0; l < LAYERS; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        specs.push_back({p + "attn_norm.weight", {D}});
        specs.push_back({p + "attn_q.weight", {D, NH * HD}});
        specs.push_back({p + "attn_k.weight", {D, NKV * HD}});
        specs.push_back({p + "attn_v.weight", {D, NKV * HD}});
        specs.push_back({p + "attn_output.weight", {NH * HD, D}});
        specs.push_back({p + "ffn_norm.weight", {D}});
        specs.push_back({p + "ffn_gate.weight", {D, FF}});
        specs.push_back({p + "ffn_up.weight", {D, FF}});
        specs.push_back({p + "ffn_down.weight", {FF, D}});
    }
    if (with_vision) append_vision_specs(specs, D, VD, VFF, VSCALE);

    GgufWriter w;
    w.header(specs.size(), 16u + (with_vision ? 13u : 0u));
    w.kv_str("general.architecture", "granite_docling");
    w.kv_u32("granite_docling.block_count", static_cast<uint32_t>(LAYERS));
    w.kv_u32("granite_docling.embedding_length", static_cast<uint32_t>(D));
    w.kv_u32("granite_docling.feed_forward_length", static_cast<uint32_t>(FF));
    w.kv_u32("granite_docling.attention.head_count", static_cast<uint32_t>(NH));
    w.kv_u32("granite_docling.attention.head_count_kv", static_cast<uint32_t>(NKV));
    w.kv_u32("granite_docling.attention.key_length", static_cast<uint32_t>(HD));
    w.kv_u32("granite_docling.vocab_size", static_cast<uint32_t>(VOCAB));
    w.kv_u32("granite_docling.context_length", 1024);
    w.kv_f32("granite_docling.attention.layer_norm_rms_epsilon", 1e-5f);
    w.kv_f32("granite_docling.rope.freq_base", 10000000.0f);
    w.kv_f32("granite_docling.embedding_scale", 12.0f);
    w.kv_f32("granite_docling.residual_scale", 0.263f);
    w.kv_f32("granite_docling.attention.scale", 1.0f / static_cast<float>(HD));
    w.kv_f32("granite_docling.logit_scale", 4.0f);
    w.kv_u32("granite_docling.image_token_id", 40);
    if (with_vision) {
        w.kv_u32("granite_docling.vision.block_count", 1);
        w.kv_u32("granite_docling.vision.embedding_length", static_cast<uint32_t>(VD));
        w.kv_u32("granite_docling.vision.feed_forward_length", static_cast<uint32_t>(VFF));
        w.kv_u32("granite_docling.vision.attention.head_count", 2);
        w.kv_u32("granite_docling.vision.image_size", 8);
        w.kv_u32("granite_docling.vision.patch_size", 2);
        w.kv_u32("granite_docling.vision.num_channels", 3);
        w.kv_u32("granite_docling.vision.out_hidden_size", static_cast<uint32_t>(D));
        w.kv_u32("granite_docling.vision.scale_factor", static_cast<uint32_t>(VSCALE));
        w.kv_bool("granite_docling.vision.use_fine_route", false);
        w.kv_f32("granite_docling.vision.layer_norm_epsilon", 1e-6f);
        w.kv_u32("granite_docling.vision.density_router_hidden_size", 0);
        w.kv_arr_i32("granite_docling.vision.deepstack_visual_indexes", {0});
    }
    uint64_t off = 0;
    for (const auto& [tname, dims] : specs) {
        uint64_t elems = 1;
        for (uint64_t dim : dims) elems *= dim;
        w.tensor(tname, dims, 0, off);
        off += ((elems * 4 + 31) / 32) * 32;
    }
    w.align(32);
    for (const auto& [tname, dims] : specs) {
        (void)tname;
        uint64_t elems = 1;
        for (uint64_t dim : dims) elems *= dim;
        for (uint64_t i = 0; i < elems; ++i) w.put<float>(0.125f);
        w.align(32);
    }
    const auto out_path = dir.path() / name;
    w.save(out_path);
    return out_path.string();
}

void test_scaling_and_rope_parity() {
    const auto h500 = tona::granite_docling_500m_preset();
    const auto h2b = tona::granite_docling_2b_preset();

    const gd::ScalingParams s500 = gd::gd_scaling_params(h500);
    EXPECT(std::fabs(s500.embedding - 12.0f) < 1e-6f);
    EXPECT(std::fabs(s500.residual - 0.263f) < 1e-6f);
    EXPECT(std::fabs(s500.attention - (1.0f / 64.0f)) < 1e-6f);
    EXPECT(std::fabs(s500.inv_logits - 0.25f) < 1e-6f);

    const gd::ScalingParams s2b = gd::gd_scaling_params(h2b);
    EXPECT(std::fabs(s2b.embedding - 12.0f) < 1e-6f);
    EXPECT(std::fabs(s2b.residual - 0.22f) < 1e-6f);
    EXPECT(std::fabs(s2b.attention - (1.0f / 128.0f)) < 1e-6f);
    EXPECT(std::fabs(s2b.inv_logits - 0.125f) < 1e-6f);

    auto zero_scale = h500;
    zero_scale.logits_scaling = 0.0f;
    EXPECT(std::fabs(gd::gd_scaling_params(zero_scale).inv_logits - 1.0f) < 1e-6f);

    const auto f500 = gd::gd_build_inv_freq(h500.n_rot, h500.rope_base);
    EXPECT(f500.size() == 32);
    EXPECT(std::fabs(f500[0] - 1.0) < 1e-12);
    EXPECT(std::fabs(f500.back() - (1.0 / std::pow(1e7, 62.0 / 64.0))) < 1e-12);

    const auto f2b = gd::gd_build_inv_freq(h2b.n_rot, h2b.rope_base);
    EXPECT(f2b.size() == 64);
    EXPECT(f2b[0] == 1.0);
    for (size_t i = 1; i < f2b.size(); ++i) EXPECT(f2b[i] < f2b[i - 1]);
}

void test_geometry_fp8_and_splits() {
    const auto h500 = tona::granite_docling_500m_preset();
    const auto h2b = tona::granite_docling_2b_preset();

    EXPECT(!gd::gd_supports_fp8(8, 0));  // Ampere A100
    EXPECT(!gd::gd_supports_fp8(8, 6));  // Ampere RTX 30xx
    EXPECT(gd::gd_supports_fp8(8, 9));   // Ada RTX 40xx
    EXPECT(gd::gd_supports_fp8(12, 0));  // Blackwell RTX 50xx

    EXPECT(gd::gd_kv_row_bytes(h500) == 28ULL * 2 * 4 * 64 * 2);
    EXPECT(gd::gd_kv_row_bytes(h2b) == 24ULL * 2 * 4 * 128 * 2);
    EXPECT(gd::gd_scratch_bytes(h2b, 512, true) > gd::gd_scratch_bytes(h2b, 512, false));
    EXPECT(gd::gd_scratch_bytes(h500, 0, false) ==
           gd::gd_scratch_per_token_bytes(h500, false) + gd::gd_weight_scratch_bytes(h500, false));

    EXPECT(gd::gd_vision_scratch_bytes(h500.vision) > 0);
    EXPECT(gd::gd_vision_scratch_bytes(h2b.vision) > gd::gd_vision_scratch_bytes(h500.vision));
    tona::GraniteDoclingVisionHparams empty_v{};
    empty_v.n_layer = 0;
    EXPECT(gd::gd_vision_scratch_bytes(empty_v) == 0);

    // Split-K model across RTX 4060 Ti (34 SMs), RTX 5060 Ti (36 SMs), RTX 4090 (128 SMs) + invalid fallback
    EXPECT(gd::gd_attn_splits(0, 0.0, h500) == 16);
    const int sp_4060 = gd::gd_attn_splits(34, 288.0, h500);
    const int sp_5060 = gd::gd_attn_splits(36, 448.0, h2b);
    const int sp_4090 = gd::gd_attn_splits(128, 1008.0, h2b);
    EXPECT(sp_4060 >= 8 && sp_4060 <= gd::kAttnSplitsMax);
    EXPECT(sp_5060 >= 8 && sp_5060 <= gd::kAttnSplitsMax);
    EXPECT(sp_4090 >= 8 && sp_4090 <= gd::kAttnSplitsMax);
}

void test_vram_planning_8gb_16gb_24gb() {
    const auto h500 = tona::granite_docling_500m_preset();
    const auto h2b = tona::granite_docling_2b_preset();
    constexpr size_t kReserve = 768ULL << 20;
    constexpr size_t kW500 = 400ULL << 20;
    constexpr size_t kW2B = 1800ULL << 20;
    const size_t v500 = (200ULL << 20) + gd::gd_vision_scratch_bytes(h500.vision);
    const size_t v2b = (800ULL << 20) + gd::gd_vision_scratch_bytes(h2b.vision);

    // 8 GB GPU (e.g. RTX 4060 Ti 8 GB): 500M reaches full 32K native context; 2B fits large document context
    const size_t usable_8g = 8 * kGiB - kReserve;
    const int ch_500_8g = gd::gd_prefill_chunk(usable_8g, kW500 + v500, h500, true);
    const int ch_2b_8g = gd::gd_prefill_chunk(usable_8g, kW2B + v2b, h2b, true);
    EXPECT(ch_500_8g == 2048);
    EXPECT(ch_2b_8g >= 1024);
    EXPECT(gd::gd_fit_context(h500, {usable_8g, kW500, v500, ch_500_8g, true, 0}) ==
           static_cast<int64_t>(h500.native_context));
    const int64_t ctx_2b_8g = gd::gd_fit_context(h2b, {usable_8g, kW2B, v2b, ch_2b_8g, true, 0});
    EXPECT(ctx_2b_8g >= 32768 && ctx_2b_8g <= static_cast<int64_t>(h2b.native_context));

    // 16 GB GPU (e.g. RTX 5060 Ti 16 GB) and 24 GB GPU (RTX 4090): both 500M and 2B hit full native context
    const size_t usable_16g = 16 * kGiB - kReserve;
    const size_t usable_24g = 24 * kGiB - kReserve;
    EXPECT(gd::gd_prefill_chunk(usable_16g, kW2B + v2b, h2b, true) == 2048);
    // Under Windows WDDM watchdog, auto chunk caps at <= 1024 (<= 512 on <= 8 GB VRAM).
    EXPECT(gd::gd_prefill_chunk(usable_8g, kW500 + v500, h500, true, true) == 512);
    EXPECT(gd::gd_prefill_chunk(usable_16g, kW2B + v2b, h2b, true, true) == 1024);
    EXPECT(gd::gd_prefill_chunk(usable_24g, kW2B + v2b, h2b, true, true) == 1024);
    EXPECT(gd::gd_fit_context(h2b, {usable_16g, kW2B, v2b, 2048, true, 0}) == static_cast<int64_t>(h2b.native_context));
    EXPECT(gd::gd_fit_context(h2b, {usable_24g, kW2B, v2b, 2048, true, 0}) == static_cast<int64_t>(h2b.native_context));
    EXPECT(gd::gd_fit_context(h2b, {usable_24g, kW2B, v2b, 2048, true, 8192}) == 8192);

    // Tight / OOM budgets degrade chunk to 256 and return 0 when < kMinContext fits
    EXPECT(gd::gd_prefill_chunk(kW2B, kW2B + v2b, h2b, true) == 256);
    EXPECT(gd::gd_fit_context(h2b, {1 * kGiB, kW2B, v2b, 256, true, 0}) == 0);
    const size_t almost_min = kW500 + gd::gd_scratch_bytes(h500, 256, false) + gd::gd_kv_row_bytes(h500) * 200;
    EXPECT(gd::gd_fit_context(h500, {almost_min, kW500, 0, 256, false, 0}) == 0);
}

void test_synthetic_model_weight_sizing() {
    TempDir dir("cuda_gd_plan");
    const std::string p_tied = build_synthetic_gguf(dir, "tied_novis.gguf", true, false);
    const std::string p_untied_vis = build_synthetic_gguf(dir, "untied_vis.gguf", false, true);

    tona::GraniteDoclingModel m_tied(p_tied);
    tona::GraniteDoclingModel m_vis(p_untied_vis);

    const size_t wb_tied = gd::gd_decoder_weight_bytes(m_tied);
    const size_t wb_untied = gd::gd_decoder_weight_bytes(m_vis);
    EXPECT(wb_tied > 0 && wb_tied % gd::kArenaAlign == 0);
    EXPECT(wb_tied == wb_untied);

    EXPECT(gd::gd_vision_weight_bytes(m_tied) == 0);
    EXPECT(gd::gd_vision_weight_bytes(m_vis) > 0);
    EXPECT(gd::gd_vision_weight_bytes(m_vis) == static_cast<size_t>(tona::vision_weight_bytes(m_vis.vision_weights())));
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

void test_cuda_shape_validation() {
    const auto h500 = tona::granite_docling_500m_preset();
    const auto h2b = tona::granite_docling_2b_preset();
    gd::gd_check_shapes(h500);
    gd::gd_check_shapes(h2b);

    auto gbad = h2b;
    gbad.d = 0;
    EXPECT(throws_runtime([&] { gd::gd_check_shapes(gbad); }));
    gbad = h2b;
    gbad.n_head_kv = 0;
    EXPECT(throws_runtime([&] { gd::gd_check_shapes(gbad); }));
    gbad = h2b;
    gbad.head_dim = 192;
    EXPECT(throws_runtime([&] { gd::gd_check_shapes(gbad); }));
    gbad = h2b;
    gbad.n_rot = 258;
    EXPECT(throws_runtime([&] { gd::gd_check_shapes(gbad); }));

    tona::Mistral3Hparams m3{};
    m3.n_layer = 40, m3.d = 5120, m3.d_ff = 16384, m3.n_head = 32, m3.n_head_kv = 8;
    m3.head_dim = 128, m3.n_rot = 128, m3.vocab = 131072;
    tona::cuda::ministral3::m3_check_shapes(m3);
    auto mbad = m3;
    mbad.d = 0;
    EXPECT(throws_runtime([&] { tona::cuda::ministral3::m3_check_shapes(mbad); }));
    mbad = m3;
    mbad.n_head = 33;
    EXPECT(throws_runtime([&] { tona::cuda::ministral3::m3_check_shapes(mbad); }));
    mbad = m3;
    mbad.head_dim = 192;
    EXPECT(throws_runtime([&] { tona::cuda::ministral3::m3_check_shapes(mbad); }));
    mbad = m3;
    mbad.n_rot = 63;
    EXPECT(throws_runtime([&] { tona::cuda::ministral3::m3_check_shapes(mbad); }));

    tona::Hparams q4{};
    q4.d = 2560;
    tona::cuda::q4_check_mtp_shapes(q4);
    tona::cuda::q4_check_mtp_prefill_shapes(q4);
    q4.d = 4096;
    tona::cuda::q4_check_mtp_shapes(q4);
    tona::cuda::q4_check_mtp_prefill_shapes(q4);
    q4.d = 0;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_mtp_shapes(q4); }));
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_mtp_prefill_shapes(q4); }));
    q4.d = 4097;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_mtp_shapes(q4); }));
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_mtp_prefill_shapes(q4); }));

    q4.ple_conv = 1, q4.ple_ngram = 3;
    tona::cuda::q4_check_ple_shapes(q4);
    q4.ple_conv = 4, q4.ple_ngram = 3;  // hist = 9 <= 16
    tona::cuda::q4_check_ple_shapes(q4);
    q4.ple_conv = 5, q4.ple_ngram = 4;  // hist = 16 <= 16
    tona::cuda::q4_check_ple_shapes(q4);
    q4.ple_conv = 0, q4.ple_ngram = 3;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_ple_shapes(q4); }));
    q4.ple_conv = 7, q4.ple_ngram = 3;  // hist = 18 > 16
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_ple_shapes(q4); }));
    q4.ple_conv = 2, q4.ple_ngram = 17;  // hist = 17 > 16
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_ple_shapes(q4); }));
}

void test_q4_qsa_and_token_validation() {
    tona::Hparams q4{};
    q4.idx_dim = 128, q4.rope_dims = 64, q4.idx_block = 4, q4.idx_top_k = 2048;
    tona::cuda::q4_check_qsa_shapes(q4);
    q4.idx_dim = 256, q4.rope_dims = 256;
    tona::cuda::q4_check_qsa_shapes(q4);
    q4.idx_dim = 0, q4.rope_dims = 0;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_qsa_shapes(q4); }));
    q4.idx_dim = 257, q4.rope_dims = 64;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_qsa_shapes(q4); }));
    q4.idx_dim = 64, q4.rope_dims = 128;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_qsa_shapes(q4); }));

    for (int idim = 1; idim <= 256; ++idim) {
        const int t = tona::cuda::kern::q4_qsa_idx_threads(idim);
        EXPECT(t >= idim);
        EXPECT(t >= 32);
        EXPECT(t <= 256);
        EXPECT((t % 32) == 0);
    }
    EXPECT(tona::cuda::kern::q4_qsa_idx_threads(48) == 64);
    EXPECT(tona::cuda::kern::q4_qsa_idx_threads(128) == 128);
    EXPECT(tona::cuda::kern::q4_qsa_idx_threads(129) == 160);
    EXPECT(tona::cuda::kern::q4_qsa_idx_threads(0) == 32);
    EXPECT(tona::cuda::kern::q4_qsa_idx_threads(512) == 256);

    const int32_t ok_toks[3] = {0, 42, 99};
    tona::cuda::check_token_ids(ok_toks, 3, 100, "test");
    tona::cuda::check_token_ids(nullptr, 0, 100, "test");
    tona::cuda::check_token_id(99, 100, "test");
    EXPECT(throws_runtime([&] { tona::cuda::check_token_ids(nullptr, 1, 100, "test"); }));
    const int32_t neg_tok[2] = {1, -1};
    EXPECT(throws_runtime([&] { tona::cuda::check_token_ids(neg_tok, 2, 100, "test"); }));
    const int32_t hi_tok[2] = {1, 100};
    EXPECT(throws_runtime([&] { tona::cuda::check_token_ids(hi_tok, 2, 100, "test"); }));
    EXPECT(throws_runtime([&] { tona::cuda::check_token_id(-1, 100, "test"); }));
    EXPECT(throws_runtime([&] { tona::cuda::check_token_id(100, 100, "test"); }));
    EXPECT(throws_runtime([&] { tona::cuda::check_token_id(0, 0, "test"); }));
}

void test_gd_q8_alignment_and_weights() {
    EXPECT(!gd::gd_q8_aligned(0) && !gd::gd_q8_aligned(-32) && !gd::gd_q8_aligned(16) && !gd::gd_q8_aligned(48));
    EXPECT(gd::gd_q8_aligned(32) && gd::gd_q8_aligned(2048));
    for (uint32_t ft : {0u, 1u, 30u}) {
        EXPECT(!gd::gd_type_needs_q8(ft));
        gd::gd_check_matrix_q8_align(ft, 16);
        gd::gd_check_matrix_q8_align(ft, 48);
    }
    for (uint32_t qt : {8u, 12u, 14u, 21u, 24u, 40u}) {
        EXPECT(gd::gd_type_needs_q8(qt));
        gd::gd_check_matrix_q8_align(qt, 32);
        gd::gd_check_matrix_q8_align(qt, 2048);
        EXPECT(throws_runtime([&] { gd::gd_check_matrix_q8_align(qt, 0); }));
        EXPECT(throws_runtime([&] { gd::gd_check_matrix_q8_align(qt, 16); }));
        EXPECT(throws_runtime([&] { gd::gd_check_matrix_q8_align(qt, 48); }));
    }

    // Build a mixed-dimension GGUF (d=32 Q8_0, d_ff=48 F32 vs. non-32-aligned quantized ffn_down).
    auto build_mixed = [](const TempDir& dir, const std::string& name, uint32_t down_type) {
        constexpr uint64_t D = 32, FF = 48, NH = 4, NKV = 2, HD = 8, VOCAB = 32;
        struct Entry {
            std::string name;
            std::vector<uint64_t> dims;
            uint32_t type;
        };
        const std::vector<Entry> ts = {
            {"token_embd.weight", {D, VOCAB}, 0},
            {"output_norm.weight", {D}, 0},
            {"blk.0.attn_norm.weight", {D}, 0},
            {"blk.0.attn_q.weight", {D, NH * HD}, 8},
            {"blk.0.attn_k.weight", {D, NKV * HD}, 8},
            {"blk.0.attn_v.weight", {D, NKV * HD}, 8},
            {"blk.0.attn_output.weight", {NH * HD, D}, 8},
            {"blk.0.ffn_norm.weight", {D}, 0},
            {"blk.0.ffn_gate.weight", {D, FF}, 8},
            {"blk.0.ffn_up.weight", {D, FF}, 8},
            {"blk.0.ffn_down.weight", {FF, D}, down_type},
        };
        GgufWriter w;
        w.header(ts.size(), 15);
        w.kv_str("general.architecture", "granite_docling");
        w.kv_u32("granite_docling.block_count", 1);
        w.kv_u32("granite_docling.embedding_length", static_cast<uint32_t>(D));
        w.kv_u32("granite_docling.feed_forward_length", static_cast<uint32_t>(FF));
        w.kv_u32("granite_docling.attention.head_count", static_cast<uint32_t>(NH));
        w.kv_u32("granite_docling.attention.head_count_kv", static_cast<uint32_t>(NKV));
        w.kv_u32("granite_docling.attention.key_length", static_cast<uint32_t>(HD));
        w.kv_u32("granite_docling.vocab_size", static_cast<uint32_t>(VOCAB));
        w.kv_u32("granite_docling.context_length", 256);
        w.kv_f32("granite_docling.attention.layer_norm_rms_epsilon", 1e-5f);
        w.kv_f32("granite_docling.rope.freq_base", 10000000.0f);
        w.kv_f32("granite_docling.embedding_scale", 1.0f);
        w.kv_f32("granite_docling.residual_scale", 1.0f);
        w.kv_f32("granite_docling.attention.scale", 1.0f / static_cast<float>(HD));
        w.kv_f32("granite_docling.logit_scale", 1.0f);
        uint64_t off = 0;
        std::vector<uint64_t> sizes;
        for (const Entry& e : ts) {
            const uint64_t rows = e.dims.size() > 1 ? e.dims[1] : 1;
            const uint64_t bytes = rows * static_cast<uint64_t>(tona::type_row_bytes(e.type, e.dims[0]));
            w.tensor(e.name, e.dims, e.type, off);
            sizes.push_back(bytes);
            off += ((bytes + 31) / 32) * 32;
        }
        w.align(32);
        for (uint64_t bytes : sizes) {
            for (uint64_t i = 0; i < bytes; ++i) w.put<uint8_t>(0);
            w.align(32);
        }
        const auto p = dir.path() / name;
        w.save(p);
        return p.string();
    };

    TempDir dir("cuda_gd_q8");
    const tona::GraniteDoclingModel ok_mixed(build_mixed(dir, "mixed_ok.gguf", 0));
    gd::gd_check_weights(ok_mixed);
    const tona::GraniteDoclingModel bad_quant(build_mixed(dir, "bad_quant.gguf", 24));
    EXPECT(throws_runtime([&] { gd::gd_check_weights(bad_quant); }));
}

}  // namespace

int main() {
    return tona::test::run("cuda_granite_docling_plan", [] {
        test_scaling_and_rope_parity();
        test_geometry_fp8_and_splits();
        test_vram_planning_8gb_16gb_24gb();
        test_synthetic_model_weight_sizing();
        test_cuda_shape_validation();
        test_q4_qsa_and_token_validation();
        test_gd_q8_alignment_and_weights();
    });
}
