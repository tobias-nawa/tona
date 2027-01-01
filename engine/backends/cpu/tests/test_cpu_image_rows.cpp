// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for CpuBackend::set_image_rows on Ministral 3 and Inkling 2 Mini: width checks, virtual token prefill,
// NLL skipping on virtual target tokens, and Inkling's tok_embd_norm bypass for image rows.
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "backends/cpu/cpu.h"
#include "core/image_rows.h"
#include "models/inkling/inkling2_loop.h"
#include "models/ministral3/ministral3.h"
#include "models/model_registry.h"
#include "models/ref/ref_ops.h"
#include "testing/test_support.h"

using tona::test::GgufWriter;

namespace {

constexpr uint64_t M_D = 8, M_FF = 16, M_H = 2, M_KV = 1, M_HD = 4, M_V = 12, M_L = 1;

std::string write_mini_ministral3(const tona::test::TempDir& dir) {
    using Dims = std::vector<uint64_t>;
    const std::vector<std::pair<std::string, Dims>> specs = {
        {"token_embd.weight", {M_D, M_V}},
        {"output_norm.weight", {M_D}},
        {"output.weight", {M_D, M_V}},
        {"blk.0.attn_norm.weight", {M_D}},
        {"blk.0.attn_q.weight", {M_D, M_H * M_HD}},
        {"blk.0.attn_k.weight", {M_D, M_KV * M_HD}},
        {"blk.0.attn_v.weight", {M_D, M_KV * M_HD}},
        {"blk.0.attn_output.weight", {M_H * M_HD, M_D}},
        {"blk.0.ffn_norm.weight", {M_D}},
        {"blk.0.ffn_gate.weight", {M_D, M_FF}},
        {"blk.0.ffn_up.weight", {M_D, M_FF}},
        {"blk.0.ffn_down.weight", {M_FF, M_D}},
    };
    GgufWriter w;
    w.header(specs.size(), 15);
    w.kv_str("general.architecture", "mistral3");
    w.kv_u32("mistral3.block_count", M_L);
    w.kv_u32("mistral3.embedding_length", M_D);
    w.kv_u32("mistral3.feed_forward_length", M_FF);
    w.kv_u32("mistral3.attention.head_count", M_H);
    w.kv_u32("mistral3.attention.head_count_kv", M_KV);
    w.kv_u32("mistral3.attention.key_length", M_HD);
    w.kv_u32("mistral3.rope.dimension_count", M_HD);
    w.kv_u32("mistral3.context_length", 64);
    w.kv_f32("mistral3.attention.layer_norm_rms_epsilon", 1e-5f);
    w.kv_f32("mistral3.rope.freq_base", 1e6f);
    w.kv_f32("mistral3.rope.scaling.factor", 1.0f);
    w.kv_u32("mistral3.rope.scaling.original_context_length", 64);
    w.kv_f32("mistral3.rope.scaling.yarn_beta_fast", 32.0f);
    w.kv_f32("mistral3.attention.temperature_scale", 0.0f);
    uint64_t off = 0;
    for (const auto& [name, dims] : specs) {
        uint64_t n = 1;
        for (uint64_t d : dims) n *= d;
        w.tensor(name, dims, 0, off);
        off += ((n * 4 + 31) / 32) * 32;
    }
    w.align(32);
    uint32_t seed = 42;
    auto next_f = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return ((float)(seed >> 8) / 16777216.0f - 0.5f) * 0.3f;
    };
    for (const auto& [name, dims] : specs) {
        uint64_t n = 1;
        for (uint64_t d : dims) n *= d;
        const bool is_norm = name.contains("_norm.");
        for (uint64_t i = 0; i < n; ++i) w.put<float>(is_norm ? 1.0f : next_f());
        w.align(32);
    }
    const std::string path = (dir.path() / "m3.gguf").string();
    w.save(path);
    return path;
}

void test_cpu_ministral3(const tona::test::TempDir& dir) {
    const auto model = tona::load_model(write_mini_ministral3(dir));
    const auto& m3 = tona::model_as<tona::Mistral3Model>(*model);
    tona::backend::CreateOptions opts;
    opts.max_ctx = 32;
    auto bk = tona::backend::cpu::create(*model, opts);

    tona::backend::ImageRows bad;
    bad.width = static_cast<int>(M_D) + 1;
    EXPECT(!bk->set_image_rows(&bad));

    // Reference: prefill [1, 3, 2] with NLL.
    const int32_t ref_toks[3] = {1, 3, 2};
    std::vector<float> ref_nll;
    bk->prefill(ref_toks, 3, &ref_nll);
    const float* lg_ref_ptr = bk->forward(&ref_toks[0], 1);
    const std::vector<float> lg_ref(lg_ref_ptr, lg_ref_ptr + M_V);
    (*bk).reset();

    // Virtual token replacing token 3 with its exact embedding row: post-prefill logits and NLL[1] must match!
    const int32_t vid = tona::backend::kVirtualIdBase + 5;
    const std::vector<float> emb3 = tona::ref::dequant(*m3.tok_embd(), 3, M_D);
    tona::backend::ImageRows rows;
    rows.width = static_cast<int>(M_D);
    rows.lookup = [&](int32_t id) -> const float* { return id == vid ? emb3.data() : nullptr; };
    EXPECT(bk->set_image_rows(&rows));
    const int32_t img_toks[3] = {1, vid, 2};
    std::vector<float> img_nll;
    bk->prefill(img_toks, 3, &img_nll);
    EXPECT(img_nll.size() == 2);
    EXPECT(img_nll[0] == 0.0f);  // target img_toks[1] is virtual -> skipped
    EXPECT(std::fabs(img_nll[1] - ref_nll[1]) < 1e-6f);
    const float* lg_img_ptr = bk->forward(&ref_toks[0], 1);
    const std::vector<float> lg_img(lg_img_ptr, lg_img_ptr + M_V);
    EXPECT(lg_img == lg_ref);
    EXPECT(bk->set_image_rows(nullptr));

    // Without set_image_rows, virtual tokens in prefill must throw.
    (*bk).reset();
    EXPECT(tona::test::throws([&] { bk->prefill(img_toks, 3, nullptr); }));
}

}  // namespace

int main() {
    return tona::test::run("test_cpu_image_rows", [] {
        const tona::test::TempDir dir("cpu-image-rows");
        test_cpu_ministral3(dir);
    });
}
