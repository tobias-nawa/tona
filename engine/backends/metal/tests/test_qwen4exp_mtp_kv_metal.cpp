// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Regression test for Metal qwen4exp dynamic KV growth with MTP head (#1066):
// Synthesizes a minimal 2-layer qwen4exp target (1 DeltaNet+PLE + 1 QSA) and matching 1-layer QSA MTP head, then
// runs prefill + decode + mtp_fill + mtp_step across small TONA_KV_STEP_INIT growth boundaries (16 -> 32 -> 64) and
// verifies bit-exact parity of MTP picks, MTP logits, and target logits against fixed capacity (TONA_KV_STEP_INIT=64).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "backends/metal/metal.h"
#include "core/registry.h"
#include "models/qwen4exp/qwen4exp.h"
#include "testing/test_support.h"

namespace {

using tona::test::GgufWriter;

constexpr uint64_t kD = 128, kVocab = 64, kNHc = 4, kHc = kNHc * kD, kHcRank = 32;
constexpr uint64_t kNLayer = 2, kFullInt = 2, kNHead = 4, kNKv = 2, kHd = 256;
constexpr uint64_t kDnK = 1, kDnV = 2, kDnHd = 128, kDnConv = 4;
constexpr uint64_t kIdxHeads = 4, kIdxDim = 128, kIdxTopK = 16, kIdxBlock = 4, kRopeDims = 64;
constexpr uint64_t kNExp = 8, kNUsed = 2, kExpFf = 64, kShFf = 64;
constexpr uint64_t kPleDim = 32, kPleNgram = 3, kPlePerGram = 2, kPleConv = 4, kPleRows = 88;
constexpr int64_t kMaxCtx = 64;

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;  // 0 = F32, 8 = Q8_0
    std::vector<uint8_t> data;
};

std::vector<uint8_t> make_f32(size_t n, std::mt19937& rng, float mean, float sd) {
    std::normal_distribution<float> nd(mean, sd);
    std::vector<uint8_t> out(n * 4);
    for (size_t i = 0; i < n; i++) {
        const float v = nd(rng);
        std::memcpy(out.data() + i * 4, &v, 4);
    }
    return out;
}

std::vector<uint8_t> make_uni_f32(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> ud(lo, hi);
    std::vector<uint8_t> out(n * 4);
    for (size_t i = 0; i < n; i++) {
        const float v = ud(rng);
        std::memcpy(out.data() + i * 4, &v, 4);
    }
    return out;
}

std::vector<uint8_t> make_q8_0(size_t n, std::mt19937& rng, float sd) {
    std::normal_distribution<float> nd(0.0f, sd);
    const size_t nblk = n / 32;
    std::vector<uint8_t> out(nblk * 34);
    for (size_t b = 0; b < nblk; b++) {
        float x[32], amax = 0.0f;
        for (int i = 0; i < 32; i++) x[i] = nd(rng), amax = std::max(amax, std::fabs(x[i]));
        const _Float16 dh = static_cast<_Float16>(amax / 127.0f);
        uint8_t* dst = out.data() + b * 34;
        std::memcpy(dst, &dh, 2);
        const float inv = static_cast<float>(dh) > 0.0f ? 1.0f / static_cast<float>(dh) : 0.0f;
        for (int i = 0; i < 32; i++) {
            dst[2 + i] =
                static_cast<uint8_t>(static_cast<int8_t>(std::clamp<long>(std::lround(x[i] * inv), -127, 127)));
        }
    }
    return out;
}

struct TensorBuilder {
    std::vector<TensorSpec>& ts;
    std::mt19937& rng;

    static size_t elems(const std::vector<uint64_t>& dm) {
        size_t n = 1;
        for (uint64_t v : dm) n *= v;
        return n;
    }
    void add_f32(const std::string& name, std::vector<uint64_t> dm, float mean, float sd) {
        const size_t n = elems(dm);
        ts.push_back({name, std::move(dm), 0, make_f32(n, rng, mean, sd)});
    }
    void add_uni(const std::string& name, std::vector<uint64_t> dm, float lo, float hi) {
        const size_t n = elems(dm);
        ts.push_back({name, std::move(dm), 0, make_uni_f32(n, rng, lo, hi)});
    }
    void add_q8(const std::string& name, std::vector<uint64_t> dm, float sd) {
        const size_t n = elems(dm);
        ts.push_back({name, std::move(dm), 8, make_q8_0(n, rng, sd)});
    }
};

void add_gr(TensorBuilder& b, const std::string& prefix, bool inject) {
    b.add_f32(prefix + "norm.weight", {kHc}, 1.0f, 0.05f);
    b.add_q8(prefix + "down.weight", {kHc, kHcRank}, 0.05f);
    b.add_q8(prefix + "up.weight", {kHcRank, kHc}, 0.05f);
    if (inject) b.add_q8(prefix + "inject.weight", {kHc, kNHc}, 0.05f);
}

void add_deltanet(TensorBuilder& b, const std::string& p) {
    const uint64_t kd = kDnK * kDnHd, vd = kDnV * kDnHd, ch = 2 * kd + vd;
    b.add_q8(p + "attn_qkv.weight", {kD, ch}, 0.06f);
    b.add_q8(p + "attn_gate.weight", {kD, vd}, 0.06f);
    b.add_q8(p + "ssm_beta.weight", {kD, kDnV}, 0.06f);
    b.add_q8(p + "ssm_alpha.weight", {kD, kDnV}, 0.06f);
    b.add_f32(p + "ssm_conv1d.weight", {kDnConv, ch}, 0.0f, 0.2f);
    b.add_uni(p + "ssm_dt.bias", {kDnV}, -1.0f, 0.5f);
    b.add_uni(p + "ssm_a", {kDnV}, -3.0f, -0.1f);
    b.add_f32(p + "ssm_norm.weight", {kDnHd}, 1.0f, 0.05f);
    b.add_q8(p + "ssm_out.weight", {vd, kD}, 0.05f);
}

void add_qsa(TensorBuilder& b, const std::string& p) {
    b.add_q8(p + "attn_q.weight", {kD, 2 * kNHead * kHd}, 0.06f);
    b.add_q8(p + "attn_k.weight", {kD, kNKv * kHd}, 0.06f);
    b.add_q8(p + "attn_v.weight", {kD, kNKv * kHd}, 0.06f);
    b.add_q8(p + "attn_output.weight", {kNHead * kHd, kD}, 0.04f);
    b.add_f32(p + "attn_q_norm.weight", {kHd}, 1.0f, 0.05f);
    b.add_f32(p + "attn_k_norm.weight", {kHd}, 1.0f, 0.05f);
    b.add_q8(p + "indexer.q_proj.weight", {kD, kIdxHeads * kIdxDim}, 0.06f);
    b.add_q8(p + "indexer.k_proj.weight", {kD, kIdxDim}, 0.06f);
    b.add_f32(p + "indexer.q_norm.weight", {kIdxDim}, 1.0f, 0.05f);
    b.add_f32(p + "indexer.k_norm.weight", {kIdxDim}, 1.0f, 0.05f);
}

void add_moe(TensorBuilder& b, const std::string& p) {
    b.add_q8(p + "ffn_gate_inp.weight", {kD, kNExp}, 0.15f);
    b.add_q8(p + "ffn_gate_exps.weight", {kD, kExpFf, kNExp}, 0.06f);
    b.add_q8(p + "ffn_up_exps.weight", {kD, kExpFf, kNExp}, 0.06f);
    b.add_q8(p + "ffn_down_exps.weight", {kExpFf, kD, kNExp}, 0.06f);
    b.add_f32(p + "ffn_gate_inp_shexp.weight", {kD}, 0.0f, 0.06f);
    b.add_q8(p + "ffn_gate_shexp.weight", {kD, kShFf}, 0.06f);
    b.add_q8(p + "ffn_up_shexp.weight", {kD, kShFf}, 0.06f);
    b.add_q8(p + "ffn_down_shexp.weight", {kShFf, kD}, 0.06f);
}

void add_ple(TensorBuilder& b, const std::string& p) {
    b.add_q8(p + "ple_key.weight", {kD, kHc}, 0.05f);
    b.add_q8(p + "ple_value.weight", {kD, kD}, 0.05f);
    b.add_f32(p + "ple_conv1d.weight", {kPleConv, kHc}, 0.0f, 0.2f);
    b.add_f32(p + "ple_norm_key.weight", {kHc}, 1.0f, 0.05f);
    b.add_f32(p + "ple_norm_query.weight", {kHc}, 1.0f, 0.05f);
    b.add_f32(p + "ple_norm_conv.weight", {kHc}, 1.0f, 0.05f);
}

void finish_gguf(GgufWriter& w, const std::vector<TensorSpec>& ts, const std::filesystem::path& path) {
    uint64_t off = 0;
    for (const TensorSpec& t : ts) {
        w.tensor(t.name, t.dims, t.type, off);
        off = (off + t.data.size() + 31) / 32 * 32;
    }
    w.align(32);
    for (const TensorSpec& t : ts) {
        w.b.insert(w.b.end(), t.data.begin(), t.data.end());
        w.align(32);
    }
    w.save(path);
}

void write_mini_target(const std::filesystem::path& path) {
    std::mt19937 rng(42);
    std::vector<TensorSpec> ts;
    TensorBuilder b{ts, rng};
    b.add_q8("token_embd.weight", {kD, kVocab}, 0.25f);
    b.add_q8("output.weight", {kD, kVocab}, 0.15f);
    add_gr(b, "output_hc_", false);
    b.add_q8("per_layer_token_embd.weight", {kPleDim, kPleRows}, 0.25f);
    for (uint32_t l = 0; l < kNLayer; l++) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_gr(b, p + "hc_attn_", true);
        add_gr(b, p + "hc_ffn_", true);
        if ((l + 1) % kFullInt == 0)
            add_qsa(b, p);
        else
            add_deltanet(b, p);
        add_moe(b, p);
        if (l == 0) add_ple(b, p);
    }
    GgufWriter w;
    w.header(ts.size(), 37);
    const std::string a = "qwen4exp.";
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_u32(a + "block_count", kNLayer);
    w.kv_u32(a + "context_length", static_cast<uint32_t>(kMaxCtx));
    w.kv_u32(a + "embedding_length", kD);
    w.kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_u32(a + "hyper_connection.count", kNHc);
    w.kv_u32(a + "hyper_connection.low_rank", kHcRank);
    w.kv_u32(a + "full_attention_interval", kFullInt);
    w.kv_u32(a + "ssm.group_count", kDnK);
    w.kv_u32(a + "ssm.time_step_rank", kDnV);
    w.kv_u32(a + "ssm.state_size", kDnHd);
    w.kv_u32(a + "ssm.inner_size", kDnV * kDnHd);
    w.kv_u32(a + "ssm.conv_kernel", kDnConv);
    w.kv_u32(a + "attention.head_count", kNHead);
    w.kv_u32(a + "attention.head_count_kv", kNKv);
    w.kv_u32(a + "attention.key_length", kHd);
    w.kv_u32(a + "attention.value_length", kHd);
    w.kv_u32(a + "rope.dimension_count", kRopeDims);
    w.kv_f32(a + "rope.freq_base", 10000.0f);
    w.kv_u32(a + "attention.indexer.head_count", kIdxHeads);
    w.kv_u32(a + "attention.indexer.key_length", kIdxDim);
    w.kv_u32(a + "attention.indexer.top_k", kIdxTopK);
    w.kv_arr_i32(a + "attention.compress_ratios", {0, static_cast<int32_t>(kIdxBlock)});
    w.kv_u32(a + "expert_count", kNExp);
    w.kv_u32(a + "expert_used_count", kNUsed);
    w.kv_u32(a + "expert_feed_forward_length", kExpFf);
    w.kv_u32(a + "expert_shared_feed_forward_length", kShFf);
    w.kv_u32(a + "embedding_length_per_layer_input", kPleDim);
    w.kv_u32(a + "ple.ngram_size", kPleNgram);
    w.kv_u32(a + "ple.heads_per_ngram", kPlePerGram);
    w.kv_u32(a + "ple.conv_kernel", kPleConv);
    w.kv_u32(a + "ple.eos_token_id", 0);
    w.kv_u32(a + "ple.image_token_id", static_cast<uint32_t>(kVocab - 1));
    w.kv_arr_i32(a + "ple.layers", {0});
    w.kv_arr_i32(a + "ple.layer_multipliers", {3, 5, 11});
    w.kv_arr_i32(a + "ple.head_vocab_sizes", {17, 19, 23, 29});
    w.kv_arr_i32(a + "ple.head_offsets", {0, 17, 36, 59});
    finish_gguf(w, ts, path);
}

void write_mini_mtp(const std::filesystem::path& path) {
    std::mt19937 rng(99);
    std::vector<TensorSpec> ts;
    TensorBuilder b{ts, rng};
    const std::string p = "blk." + std::to_string(kNLayer) + ".";
    add_gr(b, p + "hc_attn_", true);
    add_gr(b, p + "hc_ffn_", true);
    add_qsa(b, p);
    add_moe(b, p);
    b.add_q8(p + "nextn.eh_proj.weight", {2 * kD, kD}, 0.06f);
    b.add_f32(p + "nextn.enorm.weight", {kD}, 1.0f, 0.05f);
    b.add_f32(p + "nextn.hnorm.weight", {kHc}, 1.0f, 0.05f);
    add_gr(b, p + "nextn.hc_head_", false);

    GgufWriter w;
    w.header(ts.size(), 15);
    const std::string a = "qwen4exp.";
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_u32(a + "nextn_predict_layers", 1);
    w.kv_u32(a + "block_count", kNLayer + 1);
    w.kv_u32(a + "embedding_length", kD);
    w.kv_u32(a + "attention.head_count", kNHead);
    w.kv_u32(a + "attention.head_count_kv", kNKv);
    w.kv_u32(a + "attention.key_length", kHd);
    w.kv_u32(a + "expert_feed_forward_length", kExpFf);
    w.kv_u32(a + "expert_shared_feed_forward_length", kShFf);
    w.kv_u32(a + "hyper_connection.count", kNHc);
    w.kv_u32(a + "hyper_connection.low_rank", kHcRank);
    w.kv_u32(a + "attention.indexer.top_k", kIdxTopK);
    w.kv_u32(a + "expert_count", kNExp);
    w.kv_u32(a + "expert_used_count", kNUsed);
    w.kv_f32(a + "rope.freq_base", 10000.0f);
    finish_gguf(w, ts, path);
}

struct StepResult {
    tona::backend::MtpPick pick;
    std::vector<float> logits;
};

struct RunTrace {
    std::vector<StepResult> mtp;
    std::vector<std::vector<float>> target_logits;
    size_t kv_before_grow = 0;
    size_t kv_after_grow = 0;
};

StepResult capture_mtp(const tona::backend::Backend& be, tona::backend::MtpPick pk) {
    const size_t n = be.mtp_rows();
    const float* lg = be.mtp_logits();
    return {pk, std::vector<float>(lg, lg + n)};
}

RunTrace run_sequence(const tona::Qwen4ExpModel& model, const tona::MtpHead& mtp, int step_init) {
    const std::string init_s = std::to_string(step_init);
    tona::test::set_env("TONA_KV_STEP_INIT", init_s.c_str());
    tona::backend::CreateOptions co;
    co.max_ctx = kMaxCtx;
    co.mtp = &mtp;
    auto be = tona::backend::registry::create("metal", model, co);
    EXPECT(be->has_mtp());

    std::vector<int32_t> seq(48);
    for (size_t i = 0; i < seq.size(); i++) seq[i] = static_cast<int32_t>((i * 11 + 3) % kVocab);

    RunTrace tr;
    // Prefill 12 tokens + 1 decode token -> pos = 13 (< 16 boundary).
    be->prefill(seq.data(), 12, nullptr);
    const float* lg0 = be->forward(&seq[12], 1);
    tr.target_logits.emplace_back(lg0, lg0 + kVocab);
    be->commit(1);
    tr.kv_before_grow = be->kv_pool_stats().vram_kv_bytes;

    // mtp_fill writes row 13; mtp_step writes rows 14, 15, then 16 (crosses 16 -> 32 boundary!) and 17.
    auto pk = be->mtp_fill(seq[13]);
    tr.mtp.push_back(capture_mtp(*be, pk));
    for (int k = 0; k < 4; k++) {
        pk = be->mtp_step(seq[14 + k]);
        tr.mtp.push_back(capture_mtp(*be, pk));
    }
    tr.kv_after_grow = be->kv_pool_stats().vram_kv_bytes;

    // Save state at pos 13, advance across 32 -> 64 boundary with mtp_step, then load_state and re-draft.
    be->save_state();
    for (int p = 13; p < 30; p++) {
        const float* lg = be->forward(&seq[p], 1);
        tr.target_logits.emplace_back(lg, lg + kVocab);
        be->commit(1);
    }
    pk = be->mtp_fill(seq[30]);
    tr.mtp.push_back(capture_mtp(*be, pk));
    for (int k = 0; k < 4; k++) {
        pk = be->mtp_step(seq[31 + k]);  // crosses 32 -> 64 boundary at pos 32
        tr.mtp.push_back(capture_mtp(*be, pk));
    }

    be->load_state();
    pk = be->mtp_fill(seq[13]);
    tr.mtp.push_back(capture_mtp(*be, pk));
    for (int k = 0; k < 4; k++) {
        pk = be->mtp_step(seq[14 + k]);
        tr.mtp.push_back(capture_mtp(*be, pk));
    }
    return tr;
}

bool picks_bit_equal(const tona::backend::MtpPick& a, const tona::backend::MtpPick& b) {
    return a.token == b.token && std::bit_cast<uint64_t>(a.q) == std::bit_cast<uint64_t>(b.q);
}

bool floats_bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) return false;
    }
    return true;
}

void verify_mtp_kv_growth_parity() {
    tona::test::set_env("TONA_DETERMINISTIC", "1");
    tona::test::set_env("TONA_SEQS", "1");
    tona::test::set_env("TONA_PREFILL_CHUNK", "64");
    tona::test::set_env("TONA_MTP_DYN", "0");

    const tona::test::TempDir dir("qwen4exp_mtp_kv_metal");
    const auto target_path = dir.path() / "mini_target.gguf";
    const auto mtp_path = dir.path() / "mini_mtp.gguf";
    write_mini_target(target_path);
    write_mini_mtp(mtp_path);

    const tona::Qwen4ExpModel model(target_path.string());
    const tona::MtpHead mtp(mtp_path.string(), model.hp());

    const RunTrace fixed = run_sequence(model, mtp, static_cast<int>(kMaxCtx));
    const RunTrace dyn = run_sequence(model, mtp, 16);

    EXPECT(dyn.kv_before_grow < fixed.kv_before_grow);
    EXPECT(dyn.kv_after_grow > dyn.kv_before_grow);
    EXPECT(dyn.mtp.size() == fixed.mtp.size());
    EXPECT(dyn.target_logits.size() == fixed.target_logits.size());

    for (size_t i = 0; i < fixed.mtp.size(); i++) {
        EXPECT(picks_bit_equal(dyn.mtp[i].pick, fixed.mtp[i].pick));
        EXPECT(floats_bit_equal(dyn.mtp[i].logits, fixed.mtp[i].logits));
    }
    for (size_t i = 0; i < fixed.target_logits.size(); i++) {
        EXPECT(floats_bit_equal(dyn.target_logits[i], fixed.target_logits[i]));
    }
}

}  // namespace

int main() {
    tona::metal::register_backend();
    return tona::test::run("qwen4exp_mtp_kv_metal", verify_mtp_kv_growth_parity);
}
