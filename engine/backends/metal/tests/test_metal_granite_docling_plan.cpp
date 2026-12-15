// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for Granite Docling V2 Metal unified-memory planning, muP scaling, NeoX RoPE frequency table,
// and synthetic tied/untied/vision GGUF weight accounting (runs on Linux and macOS without a GPU).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "backends/metal/models/granite_docling/plan.h"
#include "backends/metal/models/inkling2/shape_check.h"
#include "models/granite_docling/granite_docling.h"
#include "models/granite_docling/hparams.h"

namespace {

int g_fail = 0;
void expect(bool c, const char* expr, int line) {
    if (!c) {
        fprintf(stderr, "%s:%d: expectation failed: %s\n", __FILE__, line, expr);
        ++g_fail;
    }
}
#define EXPECT(c) expect((c), #c, __LINE__)

struct GgufBuf {
    std::vector<uint8_t> d;
    template <class T>
    void put(T v) {
        const size_t n = d.size();
        d.resize(n + sizeof(T));
        std::memcpy(d.data() + n, &v, sizeof(T));
    }
    void str(const std::string& s) {
        put<uint64_t>(s.size());
        d.insert(d.end(), s.begin(), s.end());
    }
    void pad(size_t a) {
        while (d.size() % a != 0) d.push_back(0);
    }
    void kv_str(const std::string& k, const std::string& v) { str(k), put<uint32_t>(8), str(v); }
    void kv_u32(const std::string& k, uint32_t v) { str(k), put<uint32_t>(4), put<uint32_t>(v); }
    void kv_f32(const std::string& k, float v) { str(k), put<uint32_t>(6), put<float>(v); }
};

struct TensorRec {
    std::string name;
    std::vector<uint64_t> dims;
    std::vector<uint8_t> data;
};

void add_f32(std::vector<TensorRec>& ts, const std::string& name, std::vector<uint64_t> dims) {
    uint64_t tot = 1;
    for (uint64_t v : dims) tot *= v;
    ts.push_back({name, std::move(dims), std::vector<uint8_t>(static_cast<size_t>(tot) * 4, 0)});
}

void add_vision_tensors(std::vector<TensorRec>& ts, uint64_t d_text) {
    const uint64_t vd = 16, vff = 32, ps = 2, gs = 4, sc = 2, md = vd * sc * sc;
    add_f32(ts, "v.patch_embd.weight", {ps, ps, 3, vd});
    add_f32(ts, "v.patch_embd.bias", {vd});
    add_f32(ts, "v.position_embd.weight", {vd, gs * gs});
    add_f32(ts, "v.blk.0.ln1.weight", {vd});
    add_f32(ts, "v.blk.0.ln1.bias", {vd});
    add_f32(ts, "v.blk.0.attn_q.weight", {vd, vd});
    add_f32(ts, "v.blk.0.attn_q.bias", {vd});
    add_f32(ts, "v.blk.0.attn_k.weight", {vd, vd});
    add_f32(ts, "v.blk.0.attn_k.bias", {vd});
    add_f32(ts, "v.blk.0.attn_v.weight", {vd, vd});
    add_f32(ts, "v.blk.0.attn_v.bias", {vd});
    add_f32(ts, "v.blk.0.attn_out.weight", {vd, vd});
    add_f32(ts, "v.blk.0.attn_out.bias", {vd});
    add_f32(ts, "v.blk.0.ln2.weight", {vd});
    add_f32(ts, "v.blk.0.ln2.bias", {vd});
    add_f32(ts, "v.blk.0.ffn_up.weight", {vd, vff});
    add_f32(ts, "v.blk.0.ffn_up.bias", {vff});
    add_f32(ts, "v.blk.0.ffn_down.weight", {vff, vd});
    add_f32(ts, "v.blk.0.ffn_down.bias", {vd});
    add_f32(ts, "v.post_ln.weight", {vd});
    add_f32(ts, "v.post_ln.bias", {vd});
    add_f32(ts, "v.conn.ln_in.weight", {vd});
    add_f32(ts, "v.conn.ln_in.bias", {vd});
    add_f32(ts, "v.conn.ln_mid.weight", {d_text});
    add_f32(ts, "v.conn.ln_mid.bias", {d_text});
    add_f32(ts, "v.conn.mlp_fc2.weight", {d_text, d_text});
    add_f32(ts, "v.conn.ln_out.weight", {d_text});
    add_f32(ts, "v.conn.ln_out.bias", {d_text});
    add_f32(ts, "v.conn.coarse.proj.weight", {md, d_text});
}

void write_synth_gguf(const std::string& path, bool tied_head, bool with_vision) {
    const uint64_t d = 32, ff = 64, nh = 4, nkv = 2, hd = 8, vocab = 32;
    std::vector<TensorRec> ts;
    add_f32(ts, "token_embd.weight", {d, vocab});
    add_f32(ts, "output_norm.weight", {d});
    if (!tied_head) add_f32(ts, "output.weight", {d, vocab});
    add_f32(ts, "blk.0.attn_norm.weight", {d});
    add_f32(ts, "blk.0.attn_q.weight", {d, nh * hd});
    add_f32(ts, "blk.0.attn_k.weight", {d, nkv * hd});
    add_f32(ts, "blk.0.attn_v.weight", {d, nkv * hd});
    add_f32(ts, "blk.0.attn_output.weight", {nh * hd, d});
    add_f32(ts, "blk.0.ffn_norm.weight", {d});
    add_f32(ts, "blk.0.ffn_gate.weight", {d, ff});
    add_f32(ts, "blk.0.ffn_up.weight", {d, ff});
    add_f32(ts, "blk.0.ffn_down.weight", {ff, d});
    if (with_vision) add_vision_tensors(ts, d);

    GgufBuf h;
    h.put<uint32_t>(0x46554747u);
    h.put<uint32_t>(3u);
    h.put<uint64_t>(ts.size());
    h.put<uint64_t>(with_vision ? 21u : 13u);
    h.kv_str("general.architecture", "granite_docling");
    h.kv_u32("granite_docling.block_count", 1);
    h.kv_u32("granite_docling.embedding_length", static_cast<uint32_t>(d));
    h.kv_u32("granite_docling.feed_forward_length", static_cast<uint32_t>(ff));
    h.kv_u32("granite_docling.attention.head_count", static_cast<uint32_t>(nh));
    h.kv_u32("granite_docling.attention.head_count_kv", static_cast<uint32_t>(nkv));
    h.kv_u32("granite_docling.attention.key_length", static_cast<uint32_t>(hd));
    h.kv_u32("granite_docling.rope.dimension_count", static_cast<uint32_t>(hd));
    h.kv_u32("granite_docling.context_length", 1024);
    h.kv_f32("granite_docling.embedding_scale", 12.0f);
    h.kv_f32("granite_docling.residual_scale", 0.263f);
    h.kv_f32("granite_docling.attention.scale", 0.125f);
    h.kv_f32("granite_docling.logit_scale", 4.0f);
    if (with_vision) {
        h.kv_u32("granite_docling.vision.block_count", 1);
        h.kv_u32("granite_docling.vision.embedding_length", 16);
        h.kv_u32("granite_docling.vision.feed_forward_length", 32);
        h.kv_u32("granite_docling.vision.attention.head_count", 2);
        h.kv_u32("granite_docling.vision.image_size", 8);
        h.kv_u32("granite_docling.vision.patch_size", 2);
        h.kv_u32("granite_docling.vision.out_hidden_size", static_cast<uint32_t>(d));
        h.kv_u32("granite_docling.vision.scale_factor", 2);
    }
    uint64_t off = 0;
    for (const auto& t : ts) {
        h.str(t.name);
        h.put<uint32_t>(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t dm : t.dims) h.put<uint64_t>(dm);
        h.put<uint32_t>(0u);
        h.put<uint64_t>(off);
        off += (t.data.size() + 31u) & ~uint64_t{31};
    }
    h.pad(32);
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(h.d.data()), static_cast<std::streamsize>(h.d.size()));
    const char z[32] = {};
    for (const auto& t : ts) {
        f.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
        const size_t pad = ((t.data.size() + 31u) & ~size_t{31}) - t.data.size();
        if (pad != 0) f.write(z, static_cast<std::streamsize>(pad));
    }
}

void test_scaling_and_rope() {
    using namespace tona::metal::gd;
    const auto h500 = tona::granite_docling_500m_preset();
    const auto h2b = tona::granite_docling_2b_preset();

    const ScalingParams s500 = gd_scaling_params(h500);
    EXPECT(std::fabs(s500.embedding - 12.0f) < 1e-6f);
    EXPECT(std::fabs(s500.residual - 0.263f) < 1e-6f);
    EXPECT(std::fabs(s500.attention - 1.0f / 64.0f) < 1e-6f);
    EXPECT(std::fabs(s500.inv_logits - 0.25f) < 1e-6f);

    const ScalingParams s2b = gd_scaling_params(h2b);
    EXPECT(std::fabs(s2b.embedding - 12.0f) < 1e-6f);
    EXPECT(std::fabs(s2b.residual - 0.22f) < 1e-6f);
    EXPECT(std::fabs(s2b.attention - 1.0f / 128.0f) < 1e-6f);
    EXPECT(std::fabs(s2b.inv_logits - 0.125f) < 1e-6f);

    auto zero_ls = h500;
    zero_ls.logits_scaling = 0.0f;
    EXPECT(gd_scaling_params(zero_ls).inv_logits == 1.0f);

    const auto f500 = gd_build_inv_freq(h500.n_rot, h500.rope_base);
    EXPECT(f500.size() == h500.n_rot / 2);
    EXPECT(std::fabs(f500[0] - 1.0) < 1e-12);
    const double exp_last_500 = 1.0 / std::pow(static_cast<double>(h500.rope_base), 62.0 / 64.0);
    EXPECT(std::fabs(f500.back() - exp_last_500) < 1e-12);

    const auto f2b = gd_build_inv_freq(h2b.n_rot, h2b.rope_base);
    EXPECT(f2b.size() == h2b.n_rot / 2);
    const double exp_last_2b = 1.0 / std::pow(static_cast<double>(h2b.rope_base), 126.0 / 128.0);
    EXPECT(std::fabs(f2b.back() - exp_last_2b) < 1e-12);
}

void test_unified_memory_plans() {
    using namespace tona::metal::gd;
    const auto h500 = tona::granite_docling_500m_preset();
    const auto h2b = tona::granite_docling_2b_preset();
    constexpr uint64_t kGiB = 1024ull << 20;

    // KV row bytes: 500M = 28*2*4*64*(2 or 4) = 28672 / 57344; 2B = 24*2*4*128*(2 or 4) = 49152 / 98304
    EXPECT(gd_kv_row_bytes(h500, true) == 28672u);
    EXPECT(gd_kv_row_bytes(h500, false) == 57344u);
    EXPECT(gd_kv_row_bytes(h2b, true) == 49152u);
    EXPECT(gd_kv_row_bytes(h2b, false) == 98304u);

    // Working-set slack: floor at 1 GiB for <=10 GiB working sets, 10% for larger unified memory
    EXPECT(gd_working_set_slack(8 * kGiB) == kGiB);
    EXPECT(gd_working_set_slack(64 * kGiB) == (64 * kGiB) / 10u);

    // 16 GB Apple Silicon (recommended working set ~11 GiB) and 64 GB Mac Studio (~48 GiB)
    const uint64_t ws16 = 11 * kGiB;
    const uint64_t ws64 = 48 * kGiB;
    const uint64_t w500 = 512ull << 20;
    const uint64_t w2b = 2048ull << 20;
    const uint64_t vs500 = gd_vision_scratch_bytes(h500.vision);
    const uint64_t vs2b = gd_vision_scratch_bytes(h2b.vision);
    EXPECT(vs500 > 0);
    EXPECT(vs2b > vs500);
    EXPECT(gd_vision_scratch_bytes(tona::GraniteDoclingVisionHparams{}) == 0);

    const int chunk500_16 = gd_prefill_chunk(ws16, w500, h500, true);
    const int chunk2b_16 = gd_prefill_chunk(ws16, w2b, h2b, true);
    const int chunk2b_64 = gd_prefill_chunk(ws64, w2b, h2b, true);
    EXPECT(chunk500_16 >= 256 && chunk500_16 <= 2048 && chunk500_16 % 32 == 0);
    EXPECT(chunk2b_16 >= 256 && chunk2b_16 <= 2048 && chunk2b_16 % 32 == 0);
    EXPECT(chunk2b_64 >= chunk2b_16 && chunk2b_64 <= 2048 && chunk2b_64 % 32 == 0);
    // Tight working set falls back cleanly to 256
    EXPECT(gd_prefill_chunk(w2b, w2b, h2b, true) == 256);

    // Context fit on 16 GB and 64 GB unified memory
    const int64_t ctx500_16 = gd_fit_context(h500, {ws16, w500, vs500, chunk500_16, 1, true, 0});
    const int64_t ctx2b_16 = gd_fit_context(h2b, {ws16, w2b, vs2b, chunk2b_16, 1, true, 0});
    const int64_t ctx2b_64 = gd_fit_context(h2b, {ws64, w2b, vs2b, chunk2b_64, 1, true, 0});
    EXPECT(ctx500_16 == static_cast<int64_t>(h500.native_context));
    EXPECT(ctx2b_16 == static_cast<int64_t>(h2b.native_context));
    EXPECT(ctx2b_64 == static_cast<int64_t>(h2b.native_context));

    // Wanted clamping, multi-sequence KV scaling, FP32 KV, and OOM / below-min rejection
    EXPECT(gd_fit_context(h2b, {ws16, w2b, vs2b, chunk2b_16, 1, true, 8192}) == 8192);
    const int64_t ctx_4seq_f32 = gd_fit_context(h2b, {ws16, w2b, vs2b, chunk2b_16, 4, false, 0});
    EXPECT(ctx_4seq_f32 >= kMinContext && ctx_4seq_f32 < static_cast<int64_t>(h2b.native_context));
    EXPECT(gd_fit_context(h2b, {w2b, w2b, vs2b, 256, 1, true, 0}) == 0);
    const uint64_t fixed = w2b + vs2b + gd_scratch_bytes(h2b, 256) + gd_working_set_slack(4 * kGiB);
    EXPECT(gd_fit_context(h2b, {fixed + gd_kv_row_bytes(h2b, true) * 10u, w2b, vs2b, 256, 1, true, 0}) == 0);
}

void test_gguf_weight_accounting() {
    using namespace tona::metal::gd;
    const auto dir = std::filesystem::temp_directory_path();
    const std::string p_tied = (dir / "test_metal_gd_tied.gguf").string();
    const std::string p_untied = (dir / "test_metal_gd_untied.gguf").string();
    const std::string p_vis = (dir / "test_metal_gd_vis.gguf").string();
    write_synth_gguf(p_tied, true, false);
    write_synth_gguf(p_untied, false, false);
    write_synth_gguf(p_vis, true, true);
    {
        const tona::GraniteDoclingModel m_tied(p_tied);
        const tona::GraniteDoclingModel m_untied(p_untied);
        const tona::GraniteDoclingModel m_vis(p_vis);
        const uint64_t w_tied = gd_decoder_weight_bytes(m_tied);
        const uint64_t w_untied = gd_decoder_weight_bytes(m_untied);
        EXPECT(w_tied > 0);
        EXPECT(w_untied == w_tied + m_untied.output()->bytes);
        EXPECT(gd_vision_weight_bytes(m_tied) == 0);
        EXPECT(gd_vision_weight_bytes(m_vis) > 0);
        EXPECT(gd_decoder_weight_bytes(m_vis) == w_tied);
    }
    std::filesystem::remove(p_tied);
    std::filesystem::remove(p_untied);
    std::filesystem::remove(p_vis);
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

void test_metal_inkling_shapes() {
    const auto base = [] {
        tona::Inkling2Hparams b{};
        b.n_layer = 24, b.d = 2304, b.vocab = 201024, b.vocab_real = 200058;
        b.n_head = 24, b.n_head_kv = 8, b.head_dim = 128, b.conv = 4, b.rel = 16;
        b.n_expert = 128, b.n_used = 8, b.expert_ff = 1152, b.res_block = 6;
        b.loop_start = 6, b.loop_end = 18, b.loop_count = 3;
        return b;
    }();
    tona::metal::ink::check_shapes(base);

    auto mini = base;
    mini.head_dim = 64, mini.n_layer = 8, mini.res_block = 2, mini.loop_start = 2, mini.loop_end = 6;
    tona::metal::ink::check_shapes(mini);

    auto h = base;
    h.d = 0;
    EXPECT(throws_runtime([&] { tona::metal::ink::check_shapes(h); }));
    h = base;
    h.vocab_real = h.vocab + 1;
    EXPECT(throws_runtime([&] { tona::metal::ink::check_shapes(h); }));
    h = base;
    h.n_head = 33 * h.n_head_kv;
    EXPECT(throws_runtime([&] { tona::metal::ink::check_shapes(h); }));
    h = base;
    h.head_dim = 257;
    EXPECT(throws_runtime([&] { tona::metal::ink::check_shapes(h); }));
    h = base;
    h.rel = 33;
    EXPECT(throws_runtime([&] { tona::metal::ink::check_shapes(h); }));
    h = base;
    h.n_expert = 1025;
    EXPECT(throws_runtime([&] { tona::metal::ink::check_shapes(h); }));
    h = base;
    h.n_used = 65;
    EXPECT(throws_runtime([&] { tona::metal::ink::check_shapes(h); }));
    h = base;
    h.expert_ff = 0;
    EXPECT(throws_runtime([&] { tona::metal::ink::check_shapes(h); }));
    h = base;
    h.res_block = 0;
    EXPECT(throws_runtime([&] { tona::metal::ink::check_shapes(h); }));
    h = base;
    h.res_block = 1;
    EXPECT(throws_runtime([&] { tona::metal::ink::check_shapes(h); }));
    h = base;
    h.loop_count = 0;
    EXPECT(throws_runtime([&] { tona::metal::ink::check_shapes(h); }));
}

void test_metal_dspark_shapes() {
    using tona::metal::ink::check_dspark_shapes;
    using tona::metal::ink::DsparkShape;

    DsparkShape base{};
    base.n_layer = 3, base.n_targets = 4, base.d = 2304, base.target_d = 2304, base.ff = 4608;
    base.nh = 24, base.nkv = 8, base.hd = 128, base.swa = 1024, base.rank = 128;
    base.markov_w1_rows = 201024, base.markov_w1_type = tona::metal::ink::kGgmlTypeBf16, base.vocab_real = 200058;
    check_dspark_shapes(base);

    auto f32_base = base;
    f32_base.markov_w1_type = tona::metal::ink::kGgmlTypeF32;
    check_dspark_shapes(f32_base);

    auto mini = base;
    mini.d = 64, mini.target_d = 64, mini.ff = 128, mini.nh = 4, mini.nkv = 2, mini.hd = 64, mini.rank = 16;
    mini.markov_w1_rows = 256, mini.vocab_real = 256;
    check_dspark_shapes(mini);

    auto s = base;
    s.n_layer = 2;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    s = base;
    s.n_targets = 3;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    s = base;
    s.d = 0;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    s = base;
    s.ff = 0;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    s = base;
    s.target_d = 1024;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    s = base;
    s.nh = 0;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    s = base;
    s.nkv = 0;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    s = base;
    s.nh = 25;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    s = base;
    s.nh = 33 * s.nkv;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    s = base;
    s.hd = 0;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    s = base;
    s.hd = 127;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    s = base;
    s.hd = 258;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    for (int64_t bad_swa : {int64_t{0}, int64_t{-1}, tona::metal::ink::kDsparkMaxSwa + 1}) {
        s = base;
        s.swa = bad_swa;
        EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    }
    s = base;
    s.rank = 0;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    s = base;
    s.markov_w1_rows = s.vocab_real - 1;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    for (uint32_t bad_type : {1u, 8u, 12u, UINT32_MAX}) {  // F16, Q8_0, Q4_K, unset
        s = base;
        s.markov_w1_type = bad_type;
        EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
    }
}

void test_metal_dspark_inject_window() {
    using tona::metal::ink::dspark_inject_window;

    // Full-attention layer (ring == 0): inject all tokens unchanged.
    const auto full = dspark_inject_window(2048, 300, 0);
    EXPECT(full.off == 0 && full.count == 2048 && full.pos == 300);

    // SWA layer with n < ring and n == ring: no overlap, inject all tokens unchanged.
    const auto under = dspark_inject_window(512, 700, 1032);
    EXPECT(under.off == 0 && under.count == 512 && under.pos == 700);
    const auto exact = dspark_inject_window(1032, 100, 1032);
    EXPECT(exact.off == 0 && exact.count == 1032 && exact.pos == 100);

    // SWA layer with n > ring: keep only the trailing ring tokens so every mapped cell is unique
    // and matches sequential injection.
    const int n = 2048, ring = 1032;
    const int64_t pos0 = 500;
    const auto clamped = dspark_inject_window(n, pos0, ring);
    EXPECT(clamped.off == n - ring && clamped.count == ring && clamped.pos == pos0 + (n - ring));

    std::vector<int> seq_ring(ring, -1);
    for (int t = 0; t < n; t++) seq_ring[(pos0 + t) % ring] = t;

    std::vector<int> par_ring(ring, -1);
    std::vector<int> writes(ring, 0);
    for (int t = 0; t < clamped.count; t++) {
        const int64_t cell = (clamped.pos + t) % ring;
        writes[cell]++;
        par_ring[cell] = clamped.off + t;
    }
    for (int c = 0; c < ring; c++) {
        EXPECT(writes[c] == 1);
        EXPECT(par_ring[c] == seq_ring[c]);
    }
}

}  // namespace

int main() {
    try {
        test_scaling_and_rope();
        test_unified_memory_plans();
        test_gguf_weight_accounting();
        test_metal_inkling_shapes();
        test_metal_dspark_shapes();
        test_metal_dspark_inject_window();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: unexpected exception: %s\n", e.what());
        return 1;
    }
    return g_fail ? 1 : 0;
}
