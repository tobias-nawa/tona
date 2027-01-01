// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for HIP DFlash drafter hyperparameter and weight-tensor validation (#1261).
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/hip/models/dflash_validate.h"
#include "gguf/gguf.h"
#include "testing/test_support.h"

namespace {

using tona::Gguf;
using tona::TensorInfo;
using tona::gpu::check_dflash_mat_tensor;
using tona::gpu::dflash_bf16_wmma_ok;
using tona::gpu::DflashTargetSpec;
using tona::gpu::validate_dflash_hparams;
using tona::gpu::validate_dflash_program;
using tona::test::GgufWriter;
using tona::test::TempDir;

template <class Fn>
bool throws_runtime(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

void kv_u64(GgufWriter& w, const std::string& k, uint64_t v) {
    w.str(k);
    w.put<uint32_t>(10);  // GGUF_TYPE_UINT64
    w.put<uint64_t>(v);
}

struct TensorEntry {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
};

struct DraftMeta {
    std::string arch = "dflash";
    uint64_t d = 256;
    uint64_t nh = 4;
    uint64_t nkv = 2;
    uint64_t hd = 128;
    uint64_t ff = 512;
    uint64_t layers = 1;
    uint64_t conv_k = 2;
    uint64_t group = 16;
    uint64_t swa = 2048;
    bool has_swa = true;
    uint64_t block_size = 8;
    uint64_t rank = 16;
    uint64_t lc_topk = 0;
    bool has_markov = false;
    bool write_markov = false;
    bool markov_non_bool = false;
    bool causal = false;
    bool write_causal = false;
    float eps = 1e-6f;
    float base = 10000.0f;
    std::vector<int32_t> target_layers{0, 1};
};

uint64_t tensor_byte_size(const TensorEntry& t) {
    const tona::GgmlTypeInfo* ti = tona::ggml_type_info(t.type);
    uint64_t elems = 1;
    for (uint64_t dm : t.dims) elems *= dm;
    return (elems / ti->block_elems) * ti->block_bytes;
}

uint32_t count_meta_kvs(const DraftMeta& m) {
    uint32_t n = 14;
    if (m.has_swa) n++;
    if (m.lc_topk > 0) n++;
    if (m.write_markov) n++;
    if (m.write_causal) n++;
    return n;
}

std::string write_dflash_gguf(const TempDir& dir, const std::string& file, const DraftMeta& m,
                              const std::vector<TensorEntry>& ts = {}) {
    GgufWriter w;
    w.header(ts.size(), count_meta_kvs(m));
    w.kv_str("general.architecture", m.arch);
    kv_u64(w, "dflash.embedding_length", m.d);
    kv_u64(w, "dflash.attention.head_count", m.nh);
    kv_u64(w, "dflash.attention.head_count_kv", m.nkv);
    kv_u64(w, "dflash.attention.key_length", m.hd);
    kv_u64(w, "dflash.feed_forward_length", m.ff);
    kv_u64(w, "dflash.block_count", m.layers);
    kv_u64(w, "dflash.conv_kernel_size", m.conv_k);
    kv_u64(w, "dflash.conv_group_size", m.group);
    if (m.has_swa) kv_u64(w, "dflash.attention.sliding_window", m.swa);
    kv_u64(w, "dflash.block_size", m.block_size);
    kv_u64(w, "dflash.selector_rank", m.rank);
    if (m.lc_topk > 0) kv_u64(w, "lilicorr.candidate_topk", m.lc_topk);
    if (m.write_markov) {
        if (m.markov_non_bool)
            w.kv_u32("dflash.has_markov_context", 1);
        else
            w.kv_bool("dflash.has_markov_context", m.has_markov);
    }
    if (m.write_causal) w.kv_bool("dflash.attention.causal", m.causal);
    w.kv_f32("dflash.attention.layer_norm_rms_epsilon", m.eps);
    w.kv_f32("dflash.rope.freq_base", m.base);
    w.kv_arr_i32("dflash.target_layers", m.target_layers);

    uint64_t off = 0;
    std::vector<uint64_t> sizes;
    sizes.reserve(ts.size());
    for (const TensorEntry& t : ts) {
        w.tensor(t.name, t.dims, t.type, off);
        const uint64_t bytes = tensor_byte_size(t);
        sizes.push_back(bytes);
        off += (bytes + 31u) & ~uint64_t{31};
    }
    w.align();
    for (uint64_t bytes : sizes) {
        w.b.resize(w.b.size() + static_cast<size_t>(bytes), 0);
        w.align();
    }
    const std::string path = (dir.path() / file).string();
    w.save(path);
    return path;
}

std::vector<TensorEntry> make_valid_tensors(const DraftMeta& m, uint32_t mat_type, bool with_sinks, bool with_scales) {
    const uint64_t d = m.d;
    const uint64_t qd = m.nh * m.hd;
    const uint64_t kvd = m.nkv * m.hd;
    const uint64_t p4 = 4u * (d / m.group);
    const uint64_t nfeat = static_cast<uint64_t>(m.target_layers.size()) * d;
    std::vector<TensorEntry> ts;
    ts.push_back({"fc.weight", {nfeat, d}, mat_type});
    if (with_scales) ts.push_back({"fc.scale", {1}, 0});
    ts.push_back({"enc.output_norm.weight", {d}, 0});
    ts.push_back({"output_norm.weight", {d}, 0});
    if (m.lc_topk == 0) ts.push_back({"selector_hidden.weight", {d, m.rank}, mat_type});
    for (uint64_t l = 0; l < m.layers; l++) {
        const std::string p = "blk." + std::to_string(l) + ".";
        ts.push_back({p + "attn_norm.weight", {d}, 0});
        ts.push_back({p + "attn_conv_base", {d, 2, 2}, 0});
        ts.push_back({p + "attn_conv_proj.weight", {d, p4}, mat_type});
        ts.push_back({p + "attn_q.weight", {d, qd}, mat_type});
        ts.push_back({p + "attn_k.weight", {d, kvd}, mat_type});
        ts.push_back({p + "attn_v.weight", {d, kvd}, mat_type});
        ts.push_back({p + "attn_q_norm.weight", {m.hd}, 0});
        ts.push_back({p + "attn_k_norm.weight", {m.hd}, 0});
        if (with_sinks) ts.push_back({p + "attn_sinks.weight", {m.nh}, 0});
        ts.push_back({p + "attn_output.weight", {qd, d}, mat_type});
        ts.push_back({p + "ffn_norm.weight", {d}, 0});
        ts.push_back({p + "ffn_conv_base", {d, 2, 2}, 0});
        ts.push_back({p + "ffn_conv_proj.weight", {d, p4}, mat_type});
        ts.push_back({p + "ffn_gate.weight", {d, m.ff}, mat_type});
        ts.push_back({p + "ffn_up.weight", {d, m.ff}, mat_type});
        ts.push_back({p + "ffn_down.weight", {m.ff, d}, mat_type});
        if (with_scales) {
            for (const char* s : {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"})
                ts.push_back({p + s + ".scale", {1}, 0});
        }
    }
    return ts;
}

DflashTargetSpec bolt_spec() {
    return {.target_d = 256,
            .target_n_layer = 4,
            .max_ctx = 8192,
            .allow_lilicorr = true,
            .allow_extra_quants = true,
            .allow_scales = true,
            .allow_sinks = true};
}

DflashTargetSpec coder_spec() {
    return {.target_d = 256,
            .target_n_layer = 4,
            .max_ctx = 8192,
            .allow_lilicorr = false,
            .allow_extra_quants = false,
            .allow_scales = false,
            .allow_sinks = false};
}

void test_bf16_wmma_guard_and_mat_check() {
    const uint8_t dummy[16] = {};
    auto make_ti = [&](uint32_t type, std::vector<uint64_t> dims, uint64_t bytes) {
        TensorInfo t;
        t.name = "w";
        t.type = type;
        t.dims = std::move(dims);
        t.bytes = bytes;
        t.data = dummy;
        return t;
    };

    // Valid BF16 2D matrices
    EXPECT(dflash_bf16_wmma_ok(make_ti(30, {32, 16}, 1024)));
    EXPECT(dflash_bf16_wmma_ok(make_ti(30, {256, 128}, 65536)));
    // Zero-dim, empty, 1D, 3D, non-BF16, unaligned, and oversized dims must return false without UB or SIGFPE.
    EXPECT(!dflash_bf16_wmma_ok(make_ti(30, {}, 0)));
    EXPECT(!dflash_bf16_wmma_ok(make_ti(30, {128}, 256)));
    EXPECT(!dflash_bf16_wmma_ok(make_ti(30, {32, 16, 2}, 2048)));
    EXPECT(!dflash_bf16_wmma_ok(make_ti(30, {0, 16}, 0)));
    EXPECT(!dflash_bf16_wmma_ok(make_ti(30, {32, 0}, 0)));
    EXPECT(!dflash_bf16_wmma_ok(make_ti(30, {48, 16}, 1536)));
    EXPECT(!dflash_bf16_wmma_ok(make_ti(30, {32, 24}, 1536)));
    EXPECT(!dflash_bf16_wmma_ok(make_ti(8, {32, 16}, 544)));
    const uint64_t huge = static_cast<uint64_t>(std::numeric_limits<int>::max()) + 32u;
    EXPECT(!dflash_bf16_wmma_ok(make_ti(30, {huge, 16}, 0)));

    // Direct mat tensor validator checks
    check_dflash_mat_tensor(make_ti(30, {64, 16}, 2048), 64, 16, false);
    check_dflash_mat_tensor(make_ti(40, {64, 16}, 576), 64, 16, true);
    EXPECT(throws_runtime([&] { check_dflash_mat_tensor(make_ti(40, {64, 16}, 576), 64, 16, false); }));
    EXPECT(throws_runtime([&] { check_dflash_mat_tensor(make_ti(40, {32, 16}, 288), 32, 16, true); }));
    EXPECT(throws_runtime([&] { check_dflash_mat_tensor(make_ti(2, {64, 16}, 576), 64, 16, true); }));
    EXPECT(throws_runtime([&] { check_dflash_mat_tensor(make_ti(30, {0, 16}, 0), 0, 16, true); }));
    EXPECT(throws_runtime([&] { check_dflash_mat_tensor(make_ti(30, {64}, 128), 64, 1, true); }));
    EXPECT(throws_runtime([&] { check_dflash_mat_tensor(make_ti(30, {64, 16}, 100), 64, 16, true); }));
    TensorInfo null_t = make_ti(30, {64, 16}, 2048);
    null_t.data = nullptr;
    EXPECT(throws_runtime([&] { check_dflash_mat_tensor(null_t, 64, 16, true); }));
}

void test_hparams_validation(const TempDir& dir) {
    const DraftMeta ok;
    const DflashTargetSpec bolt = bolt_spec();
    const std::vector<int64_t> taps{0, 1};

    auto bad = [&](const std::string& name, auto mutate, DflashTargetSpec sp = bolt_spec(),
                   const std::vector<int64_t>& fl = {0, 1}) {
        DraftMeta m = ok;
        mutate(m);
        const Gguf g(write_dflash_gguf(dir, name, m));
        EXPECT(throws_runtime([&] { (void)validate_dflash_hparams(g, sp, fl); }));
    };

    // Valid baseline and explicit has_markov_context = false pass
    {
        DraftMeta m = ok;
        m.write_markov = true;
        m.has_markov = false;
        const Gguf g(write_dflash_gguf(dir, "hp_ok.gguf", m));
        const auto D = validate_dflash_hparams(g, bolt, taps);
        EXPECT(D.nh == 4 && D.nkv == 2 && D.hd == 128 && D.p4 == 64 && D.layers == 1);
    }

    // DSpark Markov rejection (true and non-bool)
    bad("hp_markov_true.gguf", [](DraftMeta& m) { m.write_markov = true, m.has_markov = true; });
    bad("hp_markov_nonbool.gguf", [](DraftMeta& m) { m.write_markov = true, m.markov_non_bool = true; });
    bad("hp_causal.gguf", [](DraftMeta& m) { m.write_causal = true, m.causal = true; });
    bad("hp_arch.gguf", [](DraftMeta& m) { m.arch = "llama"; });

    // Divisibility and zero-dim traps (host SIGFPE and GPU OOB)
    bad("hp_grp0.gguf", [](DraftMeta& m) { m.group = 0; });
    bad("hp_grp_rem.gguf", [](DraftMeta& m) { m.group = 24; });
    bad("hp_nh0.gguf", [](DraftMeta& m) { m.nh = 0; });
    bad("hp_nkv0.gguf", [](DraftMeta& m) { m.nkv = 0; });
    bad("hp_nkv_rem.gguf", [](DraftMeta& m) { m.nh = 5, m.nkv = 2; });
    bad("hp_hd64.gguf", [](DraftMeta& m) { m.hd = 64; });
    bad("hp_conv3.gguf", [](DraftMeta& m) { m.conv_k = 3; });
    bad("hp_d_mismatch.gguf", [](DraftMeta& m) { m.d = 512; });
    bad("hp_ff0.gguf", [](DraftMeta& m) { m.ff = 0; });
    bad("hp_ff_unaligned.gguf", [](DraftMeta& m) { m.ff = 100; });
    bad("hp_layers0.gguf", [](DraftMeta& m) { m.layers = 0; });
    bad("hp_layers257.gguf", [](DraftMeta& m) { m.layers = 257; });
    bad("hp_layers_u64.gguf", [](DraftMeta& m) { m.layers = (1ULL << 32) + 1ULL; });
    bad("hp_rank0.gguf", [](DraftMeta& m) { m.rank = 0; });
    bad("hp_bs1.gguf", [](DraftMeta& m) { m.block_size = 1; });

    // Sliding window / MAX_CELLS - 512 bounds and signed-overflow trap
    {
        DraftMeta m = ok;
        m.swa = 3576;  // 3576 + 8 == 3584 == MAX_CELLS - 512
        const Gguf g(write_dflash_gguf(dir, "hp_swa_exact.gguf", m));
        EXPECT(validate_dflash_hparams(g, bolt, taps).swa == 3576);
    }
    bad("hp_swa_over.gguf", [](DraftMeta& m) { m.swa = 3577; });
    bad("hp_swa_neg.gguf", [](DraftMeta& m) { m.swa = 0x80000000ULL; });
    bad("hp_noswa_ctx_over.gguf", [](DraftMeta& m) { m.has_swa = false; });
    {
        DraftMeta m = ok;
        m.has_swa = false;
        DflashTargetSpec small_ctx = bolt;
        small_ctx.max_ctx = 3584;
        const Gguf g(write_dflash_gguf(dir, "hp_noswa_ok.gguf", m));
        EXPECT(validate_dflash_hparams(g, small_ctx, taps).ring == 3584);
    }

    // Tap index bounds, duplicate rejection, and feat_layers consistency
    bad("hp_taps_empty.gguf", [](DraftMeta& m) { m.target_layers.clear(); }, bolt, {});
    bad("hp_taps_neg.gguf", [](DraftMeta& m) { m.target_layers = {-1, 0}; }, bolt, {-1, 0});
    bad("hp_taps_oob.gguf", [](DraftMeta& m) { m.target_layers = {0, 4}; }, bolt, {0, 4});
    bad("hp_taps_dup.gguf", [](DraftMeta& m) { m.target_layers = {1, 1}; }, bolt, {1, 1});
    bad("hp_taps_mismatch.gguf", [](DraftMeta&) {}, bolt, {0, 2});

    // LiLiCorr disallowed on Qwen4Exp; block_size > BMAX rejected on LiLiCorr
    bad("hp_lc_coder.gguf", [](DraftMeta& m) { m.lc_topk = 8; }, coder_spec());
    bad("hp_lc_bs9.gguf", [](DraftMeta& m) { m.lc_topk = 8, m.block_size = 9; }, bolt);
}

void test_valid_programs(const TempDir& dir) {
    const std::vector<int64_t> taps{0, 1};

    // Valid Nemotron-H LiLiCorr program with BF16 weights, sinks, and optional scales
    {
        DraftMeta m;
        m.lc_topk = 8;
        m.rank = 0;
        const auto ts = make_valid_tensors(m, 30, true, true);
        const Gguf g(write_dflash_gguf(dir, "prog_bolt_lc.gguf", m, ts));
        const auto D = validate_dflash_program(g, bolt_spec(), taps);
        EXPECT(D.has_lilicorr && D.rank == 0 && D.qd == 512 && D.kvd == 256 && D.nfeat == 512);
    }

    // Valid Nemotron-H LiLiCorr program with NVFP4 weights (extra quant type 40 allowed on Bolt)
    {
        DraftMeta m;
        m.lc_topk = 8;
        m.rank = 0;
        const auto ts = make_valid_tensors(m, 40, true, true);
        const Gguf g(write_dflash_gguf(dir, "prog_bolt_nvfp4.gguf", m, ts));
        (void)validate_dflash_program(g, bolt_spec(), taps);
    }

    // Valid Qwen4Exp DFlash2 program (base BF16 weights, selector_hidden.weight)
    {
        DraftMeta m;
        const auto ts = make_valid_tensors(m, 30, false, false);
        const Gguf g(write_dflash_gguf(dir, "prog_coder_ok.gguf", m, ts));
        const auto D = validate_dflash_program(g, coder_spec(), taps);
        EXPECT(!D.has_lilicorr && D.rank == 16 && D.p4 == 64);
    }
}

void test_malformed_programs(const TempDir& dir) {
    const std::vector<int64_t> taps{0, 1};

    // Qwen4Exp must reject NVFP4 (extra quant type 40 not compiled into Qwen4ExpProfile)
    {
        DraftMeta m;
        const auto ts = make_valid_tensors(m, 40, false, false);
        const Gguf g(write_dflash_gguf(dir, "prog_coder_nvfp4.gguf", m, ts));
        EXPECT(throws_runtime([&] { (void)validate_dflash_program(g, coder_spec(), taps); }));
    }

    // Crafted GGUFs with missing tensor, wrong 2D shape, wrong 1D rank, or bad scale type must fail
    auto bad_tensors = [&](const std::string& file, auto mutate, DflashTargetSpec sp = coder_spec()) {
        DraftMeta m;
        auto ts = make_valid_tensors(m, 30, sp.allow_sinks, sp.allow_scales);
        mutate(ts);
        const Gguf g(write_dflash_gguf(dir, file, m, ts));
        EXPECT(throws_runtime([&] { (void)validate_dflash_program(g, sp, taps); }));
    };

    bad_tensors("prog_missing_q.gguf", [](std::vector<TensorEntry>& ts) {
        std::erase_if(ts, [](const TensorEntry& t) { return t.name == "blk.0.attn_q.weight"; });
    });
    bad_tensors("prog_bad_fc_shape.gguf", [](std::vector<TensorEntry>& ts) {
        for (auto& t : ts)
            if (t.name == "fc.weight") t.dims = {256, 256};
    });
    bad_tensors("prog_1d_conv_proj.gguf", [](std::vector<TensorEntry>& ts) {
        for (auto& t : ts)
            if (t.name == "blk.0.attn_conv_proj.weight") t.dims = {256 * 64};
    });
    bad_tensors("prog_1d_conv_base.gguf", [](std::vector<TensorEntry>& ts) {
        for (auto& t : ts)
            if (t.name == "blk.0.attn_conv_base") t.dims = {256 * 4};
    });
    bad_tensors("prog_bad_ffn_down.gguf", [](std::vector<TensorEntry>& ts) {
        for (auto& t : ts)
            if (t.name == "blk.0.ffn_down.weight") t.dims = {256, 256};
    });
    bad_tensors(
        "prog_bad_scale_type.gguf",
        [](std::vector<TensorEntry>& ts) {
            for (auto& t : ts)
                if (t.name == "fc.scale") t.type = 30;  // BF16 instead of F32
        },
        bolt_spec());
}

}  // namespace

int main() {
    return tona::test::run("hip_dflash_validate", [] {
        const TempDir dir("hip_dflash_validate");
        test_bf16_wmma_guard_and_mat_check();
        test_hparams_validation(dir);
        test_valid_programs(dir);
        test_malformed_programs(dir);
    });
}
