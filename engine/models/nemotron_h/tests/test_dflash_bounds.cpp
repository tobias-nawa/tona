// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for DFlash loader validation and runtime bounds checks: mask_token_id, target_layers, block_count,
// selector_top_k, DFlash::embed, and DFlash::select row bounds.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf/gguf.h"
#include "models/binder.h"
#include "models/model_base.h"
#include "models/model_registry.h"
#include "models/nemotron_h/dflash.h"
#include "models/nemotron_h/ref/lilicorr.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using namespace tona::test::lc;

namespace {

template <class E, class Fn>
bool throws_msg(Fn&& fn, const char* substr) {
    try {
        fn();
    } catch (const E& e) {
        return std::string(e.what()).contains(substr);
    }
    return false;
}

struct MetaCfg {
    uint64_t mask_id = 5;
    bool mask_as_u64 = false;
    uint64_t block_count = 1;
    std::vector<int32_t> target_layers{0, 1};
    uint32_t sel_topk = 4;
    uint64_t head_count = 2;
    bool head_count_as_u64 = false;
    uint32_t key_length = 4;
    uint64_t ff_length = 8;
    bool ff_as_u64 = false;
    uint64_t sel_rank = 4;
    bool sel_rank_as_u64 = false;
    bool omit_swa = false;
};

// Writes a metadata-only DFlash2 GGUF with arbitrary uint64 fields (no layer tensors needed for early load-time
// rejection checks).
std::string write_meta_draft(const tona::test::TempDir& dir, const std::string& file, const MetaCfg& c) {
    tona::test::GgufWriter w;
    w.header(0, c.omit_swa ? 17 : 18);
    w.kv_str("general.architecture", "dflash");
    // GGUF v3 type 10 is UINT64; write uint64_t directly for large metadata bounds tests.
    constexpr uint32_t kGgufU64 = 10;
    auto put_u64_or_u32 = [&](const char* key, uint64_t val, bool as_u64) {
        if (as_u64) {
            w.str(key);
            w.put<uint32_t>(kGgufU64);
            w.put<uint64_t>(val);
        } else {
            w.kv_u32(key, static_cast<uint32_t>(val));
        }
    };
    put_u64_or_u32("dflash.block_count", c.block_count, true);
    w.kv_u32("dflash.embedding_length", D);
    put_u64_or_u32("dflash.feed_forward_length", c.ff_length, c.ff_as_u64);
    put_u64_or_u32("dflash.attention.head_count", c.head_count, c.head_count_as_u64);
    w.kv_u32("dflash.attention.head_count_kv", 1);
    w.kv_u32("dflash.attention.key_length", c.key_length);
    if (!c.omit_swa) w.kv_u32("dflash.attention.sliding_window", 16);
    w.kv_u32("dflash.block_size", 4);
    w.kv_u32("dflash.conv_kernel_size", 2);
    w.kv_u32("dflash.conv_group_size", 4);
    put_u64_or_u32("dflash.selector_rank", c.sel_rank, c.sel_rank_as_u64);
    w.kv_u32("dflash.selector_top_k", c.sel_topk);
    w.kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_f32("dflash.rope.freq_base", 10000.0f);
    put_u64_or_u32("tokenizer.ggml.mask_token_id", c.mask_id, c.mask_as_u64);
    w.kv_arr_i32("dflash.target_layers", c.target_layers);
    w.kv_bool("dflash.attention.causal", false);
    w.align();
    const std::string path = (dir.path() / file).string();
    w.save(path);
    return path;
}

DraftCfg make_dflash2_cfg() {
    DraftCfg c;
    c.block_size = 4;
    c.lilicorr = false;
    c.sel_rank = 4;
    c.sel_topk = 4;
    c.with_sinks = false;
    c.with_scales = false;
    return c;
}

void test_mask_token_validation(const tona::test::TempDir& dir, const tona::ModelBase& base) {
    // mask_token_id == target vocab and > target vocab must fail on load
    EXPECT(throws_msg<std::runtime_error>(
        [&] { tona::ref::DFlash(tona::Gguf(write_meta_draft(dir, "m_eq.gguf", {.mask_id = VOCAB})), base); },
        "mask_token_id"));
    EXPECT(throws_msg<std::runtime_error>(
        [&] { tona::ref::DFlash(tona::Gguf(write_meta_draft(dir, "m_hi.gguf", {.mask_id = VOCAB + 50})), base); },
        "mask_token_id"));
    // mask_token_id > INT32_MAX (both uint32 with high bit set and uint64 whose low 32 bits are in-range 1)
    const uint64_t over_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1u;
    EXPECT(throws_msg<std::runtime_error>(
        [&] { tona::ref::DFlash(tona::Gguf(write_meta_draft(dir, "m_u32.gguf", {.mask_id = over_i32})), base); },
        "mask_token_id"));
    EXPECT(throws_msg<std::runtime_error>(
        [&] {
            tona::ref::DFlash(
                tona::Gguf(write_meta_draft(dir, "m_u64.gguf", {.mask_id = 0x100000001ULL, .mask_as_u64 = true})),
                base);
        },
        "mask_token_id"));

    // Boundary valid mask_token_id values: 0 and VOCAB - 1
    DraftCfg ok = make_dflash2_cfg();
    ok.mask_id = 0;
    EXPECT(tona::ref::DFlash(tona::Gguf(write_draft(dir, "m_zero.gguf", ok)), base).mask_token() == 0);
    ok.mask_id = static_cast<uint32_t>(VOCAB - 1);
    EXPECT(tona::ref::DFlash(tona::Gguf(write_draft(dir, "m_last.gguf", ok)), base).mask_token() ==
           static_cast<int32_t>(VOCAB - 1));
}

// `in` as a model that visits its layers more than once: a drafter may tap `taps` states, more than it has layers
class LoopedTarget final : public tona::ModelBase {
public:
    LoopedTarget(const tona::ModelBase& in, const std::string& path, uint32_t taps)
        : tona::ModelBase(in.arch(), path), in_(in), taps_(taps) {
        set_dims(in.dims());
    }
    tona::WeightPlan plan() const override { return in_.plan(); }
    tona::T embedding_table() const override { return in_.embedding_table(); }
    tona::T lm_head() const override { return in_.lm_head(); }
    tona::ChatFamily chat_family() const override { return in_.chat_family(); }
    tona::MtpSource mtp_source() const override { return in_.mtp_source(); }
    uint32_t drafter_taps() const override { return taps_; }
    void fingerprint(tona::Hasher& h) const override { in_.fingerprint(h); }
    std::string describe() const override { return in_.describe(); }

private:
    const tona::ModelBase& in_;
    uint32_t taps_;
};

// The bound of target_layers is what the model says a drafter may tap, not its number of physical layers: the DSpark
// drafter of Inkling 2 Mini (24 layers, 48 visits) taps 5 23 41 48
void test_target_layers_follow_the_taps_of_the_model(const tona::test::TempDir& dir, const tona::ModelBase& base,
                                                     const std::string& base_path) {
    const LoopedTarget looped(base, base_path, 5);  // 2 layers, taps 0 to 4
    // In range: the load goes on to the next check (block_count), so the taps were accepted
    EXPECT(throws_msg<std::runtime_error>(
        [&] {
            tona::ref::DFlash(
                tona::Gguf(write_meta_draft(dir, "taps_ok.gguf", {.block_count = 0, .target_layers = {0, 4}})), looped);
        },
        "block_count"));
    EXPECT(throws_msg<std::runtime_error>(
        [&] {
            tona::ref::DFlash(
                tona::Gguf(write_meta_draft(dir, "taps_hi.gguf", {.block_count = 0, .target_layers = {0, 5}})), looped);
        },
        "target_layers"));
    // The same file on the model without a loop: refused, 4 is past its 2 layers
    EXPECT(throws_msg<std::runtime_error>(
        [&] {
            tona::ref::DFlash(
                tona::Gguf(write_meta_draft(dir, "taps_flat.gguf", {.block_count = 0, .target_layers = {0, 4}})), base);
        },
        "target_layers"));
}

void test_target_layers_and_block_count(const tona::test::TempDir& dir, const tona::ModelBase& base) {
    // Target model has 2 layers (0 and 1): empty, negative, == n_layer, and > n_layer must fail
    EXPECT(throws_msg<std::runtime_error>(
        [&] { tona::ref::DFlash(tona::Gguf(write_meta_draft(dir, "tl_empty.gguf", {.target_layers = {}})), base); },
        "shapes"));
    EXPECT(throws_msg<std::runtime_error>(
        [&] { tona::ref::DFlash(tona::Gguf(write_meta_draft(dir, "tl_neg.gguf", {.target_layers = {-1, 0}})), base); },
        "target_layers"));
    EXPECT(throws_msg<std::runtime_error>(
        [&] { tona::ref::DFlash(tona::Gguf(write_meta_draft(dir, "tl_eq.gguf", {.target_layers = {0, 2}})), base); },
        "target_layers"));
    EXPECT(throws_msg<std::runtime_error>(
        [&] { tona::ref::DFlash(tona::Gguf(write_meta_draft(dir, "tl_hi.gguf", {.target_layers = {0, 99}})), base); },
        "target_layers"));

    // block_count == 0 and block_count > 256 must fail before layers_.resize()
    EXPECT(throws_msg<std::runtime_error>(
        [&] { tona::ref::DFlash(tona::Gguf(write_meta_draft(dir, "bc_0.gguf", {.block_count = 0})), base); },
        "block_count"));
    EXPECT(throws_msg<std::runtime_error>(
        [&] { tona::ref::DFlash(tona::Gguf(write_meta_draft(dir, "bc_257.gguf", {.block_count = 257})), base); },
        "block_count"));
    EXPECT(throws_msg<std::runtime_error>(
        [&] { tona::ref::DFlash(tona::Gguf(write_meta_draft(dir, "bc_huge.gguf", {.block_count = 10000000})), base); },
        "block_count"));
}

void test_selector_top_k_and_runtime_bounds(const tona::test::TempDir& dir, const tona::ModelBase& base) {
    // selector_top_k > target_vocab must be rejected on load
    EXPECT(throws_msg<std::runtime_error>(
        [&] {
            tona::ref::DFlash(
                tona::Gguf(write_meta_draft(dir, "tk_over.gguf", {.sel_topk = static_cast<uint32_t>(VOCAB + 1)})),
                base);
        },
        "selector_top_k"));

    // Exact boundary selector_top_k == target_vocab loads and selects cleanly
    DraftCfg full_k = make_dflash2_cfg();
    full_k.sel_topk = static_cast<uint32_t>(VOCAB);
    const tona::Gguf g_full(write_draft(dir, "tk_exact.gguf", full_k));
    const tona::ref::DFlash dfl_full(g_full, base);

    // DFlash::embed accepts [0, VOCAB) and throws std::out_of_range for negative and >= VOCAB
    std::vector<float> row(D, 0.0f);
    dfl_full.embed(0, row.data());
    dfl_full.embed(static_cast<int32_t>(VOCAB - 1), row.data());
    EXPECT(throws_msg<std::out_of_range>([&] { dfl_full.embed(-1, row.data()); }, "embedding"));
    EXPECT(throws_msg<std::out_of_range>([&] { dfl_full.embed(std::numeric_limits<int32_t>::min(), row.data()); },
                                         "embedding"));
    EXPECT(
        throws_msg<std::out_of_range>([&] { dfl_full.embed(static_cast<int32_t>(VOCAB), row.data()); }, "embedding"));
    EXPECT(throws_msg<std::out_of_range>([&] { dfl_full.embed(static_cast<int32_t>(VOCAB + 100), row.data()); },
                                         "embedding"));

    // DFlash::select bounds: valid greedy, valid PickFn with clamped OOB index, and OOB last token rejected
    std::vector<float> logits(3 * VOCAB, -1.0f);
    std::vector<float> gate(size_t{3} * 4, 0.25f);
    for (size_t s = 0; s < 3; s++) logits[s * VOCAB + 3] = 4.0f;
    std::vector<float> probs;
    const auto greedy = dfl_full.select(1, logits.data(), gate.data(), 4, &probs);
    EXPECT(greedy.size() == 3 && probs.size() == 3);
    for (int32_t t : greedy) EXPECT(t >= 0 && t < static_cast<int32_t>(VOCAB));

    const auto clamped = dfl_full.select(1, logits.data(), gate.data(), 4, nullptr,
                                         [](const std::vector<int32_t>& cand, const std::vector<float>& sc) {
                                             EXPECT(cand.size() == VOCAB && sc.size() == VOCAB);
                                             return 999;  // clamped to cand.size() - 1
                                         });
    EXPECT(clamped.size() == 3);

    EXPECT(
        throws_msg<std::out_of_range>([&] { (void)dfl_full.select(-1, logits.data(), gate.data(), 4); }, "selector"));
    EXPECT(throws_msg<std::out_of_range>(
        [&] { (void)dfl_full.select(static_cast<int32_t>(VOCAB), logits.data(), gate.data(), 4); }, "selector"));
}

void test_lilicorr_layer_bounds_and_overflow(const tona::test::TempDir& dir, const tona::ModelBase& base) {
    const tona::Gguf empty_g(write_meta_draft(dir, "lc_empty.gguf", {}));
    const tona::Gguf valid_g(write_draft(dir, "lc_one_tensor.gguf", make_dflash2_cfg()));
    auto make_params = [](int64_t n_layer_base, int64_t layers) {
        tona::ref::LiLiCorrParams p{};
        p.n_embd = D;
        p.n_layer_base = n_layer_base;
        p.block_size = 4;
        p.hidden = D;
        p.top_k = 4;
        p.heads = 2;
        p.layers = layers;
        p.factor_dim = 4;
        p.mlp_hidden = 8;
        return p;
    };

    // Huge layer count (0x7FFFFFFF), > 256, and > tensor count must fail before layers_ allocation
    EXPECT(throws_msg<std::runtime_error>(
        [&] {
            tona::Binder b(valid_g, "LiLiCorr");
            (void)tona::ref::LiLiCorr(b, base, make_params(1, 0x7FFFFFFF));
        },
        "num_layers"));
    EXPECT(throws_msg<std::runtime_error>(
        [&] {
            tona::Binder b(valid_g, "LiLiCorr");
            (void)tona::ref::LiLiCorr(b, base, make_params(1, 257));
        },
        "num_layers"));
    EXPECT(throws_msg<std::runtime_error>(
        [&] {
            tona::Binder b(empty_g, "LiLiCorr");
            (void)tona::ref::LiLiCorr(b, base, make_params(1, 1));
        },
        "num_layers"));

    // Signed overflow (n_layer_base + layers > INT64_MAX) and negative n_layer_base must fail cleanly
    EXPECT(throws_msg<std::runtime_error>(
        [&] {
            tona::Binder b(valid_g, "LiLiCorr");
            (void)tona::ref::LiLiCorr(b, base, make_params(std::numeric_limits<int64_t>::max(), 1));
        },
        "overflow"));
    EXPECT(throws_msg<std::runtime_error>(
        [&] {
            tona::Binder b(valid_g, "LiLiCorr");
            (void)tona::ref::LiLiCorr(b, base, make_params(-1, 1));
        },
        "overflow"));
}

void test_hparam_overflow_and_odd_head_dim(const tona::test::TempDir& dir, const tona::ModelBase& base) {
    // head_count = (1ULL << 58) + 1 would overflow signed 64-bit n_head_ * hd_ without Binder::u32 bounds.
    EXPECT(throws_msg<std::runtime_error>(
        [&] {
            tona::ref::DFlash(tona::Gguf(write_meta_draft(dir, "hc_ovf.gguf",
                                                          {.head_count = (1ULL << 58) + 1, .head_count_as_u64 = true})),
                              base);
        },
        "too large"));
    // Odd key_length must fail because draft_rope rotates pairs of dimensions.
    EXPECT(throws_msg<std::runtime_error>(
        [&] { tona::ref::DFlash(tona::Gguf(write_meta_draft(dir, "hd_odd.gguf", {.key_length = 63})), base); },
        "head dim"));
    // Required and optional u64 keys > UINT32_MAX must fail cleanly.
    EXPECT(throws_msg<std::runtime_error>(
        [&] {
            tona::ref::DFlash(
                tona::Gguf(write_meta_draft(dir, "ff_u64.gguf", {.ff_length = 0x100000001ULL, .ff_as_u64 = true})),
                base);
        },
        "too large"));
    EXPECT(throws_msg<std::runtime_error>(
        [&] {
            tona::ref::DFlash(
                tona::Gguf(write_meta_draft(dir, "rk_u64.gguf", {.sel_rank = 0x100000001ULL, .sel_rank_as_u64 = true})),
                base);
        },
        "too large"));
    // Missing optional sliding_window exercises the default-zero path cleanly before block_count check.
    EXPECT(throws_msg<std::runtime_error>(
        [&] {
            tona::ref::DFlash(tona::Gguf(write_meta_draft(dir, "no_swa.gguf", {.block_count = 0, .omit_swa = true})),
                              base);
        },
        "block_count"));
}

}  // namespace

int main() {
    return tona::test::run("dflash_bounds", [] {
        const tona::test::TempDir dir("dflash_bounds");
        const std::string base_path = write_tiny_bolt(dir, "bolt.gguf");
        const auto base = tona::load_model(base_path);
        test_mask_token_validation(dir, *base);
        test_target_layers_and_block_count(dir, *base);
        test_target_layers_follow_the_taps_of_the_model(dir, *base, base_path);
        test_selector_top_k_and_runtime_bounds(dir, *base);
        test_lilicorr_layer_bounds_and_overflow(dir, *base);
        test_hparam_overflow_and_odd_head_dim(dir, *base);
    });
}
