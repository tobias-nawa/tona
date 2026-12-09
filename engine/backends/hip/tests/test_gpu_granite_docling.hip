// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GPU parity tests for the HIP Granite Docling V2 backend against the CPU reference oracle and vision encoder:
// exercises both hd=64 (500M-shaped, with SigLIP2 + coarse/fine connector + density router + DeepStack) and hd=128
// (2B-shaped, WMMA FlashAttention), wide prefill, decode + HIP graph, set_image_rows, and KV stash/unstash.
// Needs the GPU, no model file.
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if __cplusplus >= 202302L
static inline bool has_sub(std::string_view s, std::string_view sub) { return s.contains(sub); }
#else
static inline bool has_sub(std::string_view s, std::string_view sub) { return s.find(sub) != std::string_view::npos; }
#endif

#include "backends/hip/models/granite_docling/backend.h"
#include "backends/hip/models/granite_docling/forward.h"
#include "models/granite_docling/granite_docling.h"
#include "models/granite_docling/ref/ref_granite_docling.h"
#include "models/granite_docling/vision.h"
#include "testing/test_support.h"

namespace gd = tona::gpu::granite_docling;

namespace {

using tona::test::GgufWriter;
using tona::test::TempDir;
using SpecList = std::vector<std::pair<std::string, std::vector<uint64_t>>>;

struct SynthCfg {
    uint64_t d = 256, ff = 512, nh = 4, nkv = 1, hd = 64, vocab = 64, layers = 2;
    bool with_vision = true;
    float residual_scale = 0.263f;
    float logits_scale = 4.0f;
};

void add_conn_specs(SpecList& specs, const std::string& p, uint64_t d, uint64_t vd, uint64_t scale) {
    const uint64_t md = vd * scale * scale;
    specs.push_back({p + "proj.weight", {md, d}});
    for (size_t k = 0; k < 2; ++k) {
        const std::string dp = p + "ds." + std::to_string(k) + ".";
        specs.push_back({dp + "ln.weight", {md}});
        specs.push_back({dp + "ln.bias", {md}});
        specs.push_back({dp + "fc1.weight", {md, d}});
        specs.push_back({dp + "fc1.bias", {d}});
        specs.push_back({dp + "fc2.weight", {d, d}});
        specs.push_back({dp + "fc2.bias", {d}});
    }
}

void add_vision_specs(SpecList& specs, uint64_t d) {
    constexpr uint64_t VD = 64, VFF = 128, VLAYERS = 2, VPATCH = 2, VCH = 3, VGRID = 4, VSCALE = 4, VRD = 16;
    specs.push_back({"v.patch_embd.weight", {VPATCH, VPATCH, VCH, VD}});
    specs.push_back({"v.patch_embd.bias", {VD}});
    specs.push_back({"v.position_embd.weight", {VD, VGRID * VGRID}});
    for (uint64_t l = 0; l < VLAYERS; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        specs.push_back({p + "ln1.weight", {VD}});
        specs.push_back({p + "ln1.bias", {VD}});
        specs.push_back({p + "attn_q.weight", {VD, VD}});
        specs.push_back({p + "attn_q.bias", {VD}});
        specs.push_back({p + "attn_k.weight", {VD, VD}});
        specs.push_back({p + "attn_k.bias", {VD}});
        specs.push_back({p + "attn_v.weight", {VD, VD}});
        specs.push_back({p + "attn_v.bias", {VD}});
        specs.push_back({p + "attn_out.weight", {VD, VD}});
        specs.push_back({p + "attn_out.bias", {VD}});
        specs.push_back({p + "ln2.weight", {VD}});
        specs.push_back({p + "ln2.bias", {VD}});
        specs.push_back({p + "ffn_up.weight", {VD, VFF}});
        specs.push_back({p + "ffn_up.bias", {VFF}});
        specs.push_back({p + "ffn_down.weight", {VFF, VD}});
        specs.push_back({p + "ffn_down.bias", {VD}});
    }
    specs.push_back({"v.post_ln.weight", {VD}});
    specs.push_back({"v.post_ln.bias", {VD}});
    specs.push_back({"v.conn.ln_in.weight", {VD}});
    specs.push_back({"v.conn.ln_in.bias", {VD}});
    specs.push_back({"v.conn.ln_mid.weight", {d}});
    specs.push_back({"v.conn.ln_mid.bias", {d}});
    specs.push_back({"v.conn.mlp_fc2.weight", {d, d}});
    specs.push_back({"v.conn.ln_out.weight", {d}});
    specs.push_back({"v.conn.ln_out.bias", {d}});
    add_conn_specs(specs, "v.conn.coarse.", d, VD, VSCALE);
    add_conn_specs(specs, "v.conn.fine.", d, VD, VSCALE / 2);
    specs.push_back({"v.router.att.weight", {VD, 1}});
    specs.push_back({"v.router.att.bias", {1}});
    specs.push_back({"v.router.norm.weight", {VD}});
    specs.push_back({"v.router.norm.bias", {VD}});
    specs.push_back({"v.router.fc1.weight", {VD, VRD}});
    specs.push_back({"v.router.fc1.bias", {VRD}});
    specs.push_back({"v.router.fc2.weight", {VRD, 1}});
    specs.push_back({"v.router.fc2.bias", {1}});
}

std::string write_synth_gguf(const TempDir& dir, const std::string& name, const SynthCfg& c) {
    SpecList specs;
    specs.push_back({"token_embd.weight", {c.d, c.vocab}});
    specs.push_back({"output_norm.weight", {c.d}});
    for (uint64_t l = 0; l < c.layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        specs.push_back({p + "attn_norm.weight", {c.d}});
        specs.push_back({p + "attn_q.weight", {c.d, c.nh * c.hd}});
        specs.push_back({p + "attn_k.weight", {c.d, c.nkv * c.hd}});
        specs.push_back({p + "attn_v.weight", {c.d, c.nkv * c.hd}});
        specs.push_back({p + "attn_output.weight", {c.nh * c.hd, c.d}});
        specs.push_back({p + "ffn_norm.weight", {c.d}});
        specs.push_back({p + "ffn_gate.weight", {c.d, c.ff}});
        specs.push_back({p + "ffn_up.weight", {c.d, c.ff}});
        specs.push_back({p + "ffn_down.weight", {c.ff, c.d}});
    }
    if (c.with_vision) add_vision_specs(specs, c.d);

    GgufWriter w;
    w.header(specs.size(), 16u + (c.with_vision ? 13u : 0u));
    w.kv_str("general.architecture", "granite_docling");
    w.kv_u32("granite_docling.block_count", (uint32_t)c.layers);
    w.kv_u32("granite_docling.embedding_length", (uint32_t)c.d);
    w.kv_u32("granite_docling.feed_forward_length", (uint32_t)c.ff);
    w.kv_u32("granite_docling.attention.head_count", (uint32_t)c.nh);
    w.kv_u32("granite_docling.attention.head_count_kv", (uint32_t)c.nkv);
    w.kv_u32("granite_docling.attention.key_length", (uint32_t)c.hd);
    w.kv_u32("granite_docling.vocab_size", (uint32_t)c.vocab);
    w.kv_u32("granite_docling.context_length", 1024);
    w.kv_f32("granite_docling.attention.layer_norm_rms_epsilon", 1e-5f);
    w.kv_f32("granite_docling.rope.freq_base", 10000000.0f);
    w.kv_f32("granite_docling.embedding_scale", 12.0f);
    w.kv_f32("granite_docling.residual_scale", c.residual_scale);
    w.kv_f32("granite_docling.attention.scale", 1.0f / (float)c.hd);
    w.kv_f32("granite_docling.logit_scale", c.logits_scale);
    w.kv_u32("granite_docling.image_token_id", 60);
    if (c.with_vision) {
        w.kv_u32("granite_docling.vision.block_count", 2);
        w.kv_u32("granite_docling.vision.embedding_length", 64);
        w.kv_u32("granite_docling.vision.feed_forward_length", 128);
        w.kv_u32("granite_docling.vision.attention.head_count", 2);
        w.kv_u32("granite_docling.vision.image_size", 8);
        w.kv_u32("granite_docling.vision.patch_size", 2);
        w.kv_u32("granite_docling.vision.num_channels", 3);
        w.kv_u32("granite_docling.vision.out_hidden_size", (uint32_t)c.d);
        w.kv_u32("granite_docling.vision.scale_factor", 4);
        w.kv_bool("granite_docling.vision.use_fine_route", true);
        w.kv_f32("granite_docling.vision.layer_norm_epsilon", 1e-6f);
        w.kv_u32("granite_docling.vision.density_router_hidden_size", 16);
        w.kv_arr_i32("granite_docling.vision.deepstack_visual_indexes", {0, 1});
    }
    uint64_t off = 0;
    for (const auto& [tname, dims] : specs) {
        uint64_t elems = 1;
        for (uint64_t dim : dims) elems *= dim;
        w.tensor(tname, dims, 0, off);
        off += ((elems * 4 + 31) / 32) * 32;
    }
    w.align(32);
    uint32_t seed = 20261207u;
    for (const auto& [tname, dims] : specs) {
        const bool is_norm = has_sub(tname, "norm") || has_sub(tname, "ln");
        const bool is_bias = has_sub(tname, "bias");
        uint64_t elems = 1;
        for (uint64_t dim : dims) elems *= dim;
        for (uint64_t i = 0; i < elems; ++i) {
            seed = seed * 1664525u + 1013904223u;
            const float u = ((float)(seed >> 8) / (float)(1u << 24)) * 2.0f - 1.0f;
            const float val = (is_norm && !is_bias) ? (0.9f + 0.1f * u) : (0.04f * u);
            w.put<float>(val);
        }
        w.align(32);
    }
    const auto path = dir.path() / name;
    w.save(path);
    return path.string();
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    EXPECT(a.size() == b.size());
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

void check_decoder_and_vision(const TempDir& dir, const SynthCfg& cfg, const std::string& tag) {
    const std::string path = write_synth_gguf(dir, tag + ".gguf", cfg);
    tona::GraniteDoclingModel m(path);
    tona::ref::GraniteDoclingOracle oracle(m);
    gd::Forward fw(m, 512);

    // 1. Wide prefill (20 tokens) + 3 decode steps (exercising HIP graph replay) vs CPU oracle
    std::vector<int32_t> prompt(20);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t)((i * 7 + 3) % cfg.vocab);
    std::vector<float> ref_logits;
    for (int32_t tok : prompt) ref_logits = oracle.step(tok);
    std::vector<float> gpu_logits(cfg.vocab, 0.0f);
    fw.run(prompt.data(), (int)prompt.size(), 1, gpu_logits.data());
    EXPECT(max_abs_diff(gpu_logits, ref_logits) < 5e-2f);

    for (int step = 0; step < 3; ++step) {
        const int32_t tok = (int32_t)((step * 11 + 5) % cfg.vocab);
        ref_logits = oracle.step(tok);
        fw.run(&tok, 1, 1, gpu_logits.data());
        EXPECT(max_abs_diff(gpu_logits, ref_logits) < 5e-2f);
    }

    // 2. Embedded GPU SigLIP2 + DeepStack + Router + prefill_vision parity
    if (cfg.with_vision) {
        std::vector<float> pixels(3 * 8 * 8, 0.0f);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = std::sin((float)i * 0.13f);
        for (bool fine : {false, true}) {
            const tona::VisionTileInput tile{pixels.data(), 8, 8, fine};
            const auto cpu_vis = tona::encode_vision_tile(m.vision_weights(), m.hp().vision, tile);
            const auto gpu_vis = fw.encode_vision(tile);
            EXPECT(gpu_vis.n_tokens == cpu_vis.n_tokens);
            EXPECT(max_abs_diff(gpu_vis.image_features, cpu_vis.image_features) < 5e-3f);
            EXPECT(gpu_vis.deepstack.size() == cpu_vis.deepstack.size());
            for (size_t k = 0; k < cpu_vis.deepstack.size(); ++k)
                EXPECT(max_abs_diff(gpu_vis.deepstack[k], cpu_vis.deepstack[k]) < 5e-3f);
            EXPECT(gpu_vis.has_router_logit == cpu_vis.has_router_logit);
            EXPECT(std::fabs(gpu_vis.router_logit - cpu_vis.router_logit) < 5e-3f);

            std::vector<int32_t> vseq(16, 1);
            for (uint32_t k = 0; k < gpu_vis.n_tokens; ++k) vseq[2 + k] = (int32_t)m.hp().image_token_id;
            oracle.reset();
            fw.reset();
            const auto ref_v = oracle.prefill_batch(vseq, &cpu_vis);
            fw.prefill_vision(vseq, gpu_vis, 1, gpu_logits.data());
            EXPECT(max_abs_diff(gpu_logits, ref_v) < 5e-2f);
        }
    }

    // 3. Backend wrapper: set_image_rows + stash/unstash roundtrip
    auto be = gd::create(m, 512);
    std::vector<float> fake_row(cfg.d, 0.02f);
    tona::backend::ImageRows rows;
    rows.width = (int)cfg.d;
    rows.lookup = [&](int32_t id) -> const float* {
        return id == tona::backend::kVirtualIdBase ? fake_row.data() : nullptr;
    };
    EXPECT(be->set_image_rows(&rows));
    const std::vector<int32_t> img_seq = {1, tona::backend::kVirtualIdBase, 2, 3};
    be->prefill(img_seq.data(), (int)img_seq.size());
    be->save_state();
    tona::backend::HostSnap snap;
    be->stash(snap);
    EXPECT(be->snap_fits(snap));
    (*be).reset();
    be->unstash(snap);
    EXPECT(be->pos() == (int64_t)img_seq.size());
    EXPECT(be->set_image_rows(nullptr));
}

}  // namespace

int main() {
    return tona::test::run("gpu_granite_docling", [] {
        TempDir dir("gpu_gd");
        check_decoder_and_vision(dir, {256, 512, 4, 1, 64, 64, 2, true, 0.263f, 4.0f}, "gd_500m_shape");
        check_decoder_and_vision(dir, {256, 512, 2, 1, 128, 64, 2, false, 0.22f, 8.0f}, "gd_2b_shape");
    });
}
