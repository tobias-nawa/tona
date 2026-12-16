// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for the Qwen3-Embedding module: Q8_0 primitives, RoPE table, sequence checks, synthetic GGUF binding,
// CPU reference (Q8_0 and F32 activation diagnostic), backend registration, and optional full model check.
#include <cmath>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "gguf/quant.h"
#include "models/qwen3_embed/embedder.h"
#include "models/qwen3_embed/q8.h"
#include "models/qwen3_embed/service.h"
#include "testing/qwen3_embed_fixture.h"
#include "testing/test_support.h"

namespace {

using namespace tona::qwen3_embed;

void test_quantize() {
    std::vector<float> x(64, 0.0f);
    for (int i = 0; i < 32; i++) x[(size_t)i] = (float)(i - 16) * 0.25f;
    Q8Rows out;
    quantize_rows(x.data(), 1, 64, out);
    EXPECT(out.d.size() == 2 && out.q.size() == 64);
    EXPECT(out.d[1] == 0.0f);
    for (int i = 32; i < 64; i++) EXPECT(out.q[(size_t)i] == 0);
    for (int i = 0; i < 32; i++) {
        const float back = (float)out.q[(size_t)i] * out.d[0];
        EXPECT(std::fabs(back - x[(size_t)i]) <= out.d[0] * 0.6f);
    }
}

void test_dot() {
    std::vector<int8_t> a(64), w(64);
    for (size_t i = 0; i < 64; i++) a[i] = (int8_t)(i - 32), w[i] = (int8_t)(31 - i);
    const float da[2] = {0.03f, 0.07f}, dw[2] = {0.05f, 0.02f};
    double want = 0;
    for (size_t b = 0; b < 2; b++) {
        int s = 0;
        for (size_t j = 0; j < 32; j++) s += a[b * 32 + j] * w[b * 32 + j];
        want += (double)s * da[b] * dw[b];
    }
    EXPECT(std::fabs(dot_blocks(a.data(), da, w.data(), dw, 2) - want) < 1e-4);
}

void test_rope_table() {
    const RopeTable t = make_rope_table(8, 10000.0f, 4);
    EXPECT(t.half == 4);
    EXPECT(t.cos[0] == 1.0f && t.sin[0] == 0.0f);  // position 0
    // position 1, pair 0: theta = 1; pair 3: theta = 10000^(-6/8)
    EXPECT(std::fabs(t.cos[4] - (float)std::cos(1.0)) < 1e-7f);
    EXPECT(std::fabs(t.sin[4 + 3] - (float)std::sin(std::pow(10000.0, -0.75))) < 1e-7f);
}

void test_check_sequence() {
    Dims d;
    d.vocab = 100;
    EXPECT(tona::test::throws([&] { check_sequence(d, {}); }));
    EXPECT(tona::test::throws([&] { check_sequence(d, {1, 100}); }));
    EXPECT(tona::test::throws([&] { check_sequence(d, {-1}); }));
    EXPECT(tona::test::throws([&] { check_sequence(d, std::vector<int32_t>(kMaxSeqTokens + 1, 1)); }));
    check_sequence(d, {1, 2, 99});
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); i++) s += (double)a[i] * b[i];
    return s;
}

class FakeEmbedder final : public Embedder {
public:
    explicit FakeEmbedder(uint32_t d) : d_(d) {}
    std::vector<std::vector<float>> embed(const std::vector<std::vector<int32_t>>& seqs) override {
        return std::vector<std::vector<float>>(seqs.size(), std::vector<float>(d_, 1.0f / std::sqrt((float)d_)));
    }
    std::string backend() const override { return "cuda-fake"; }

private:
    uint32_t d_;
};

void test_q8_matmul_and_unpack() {
    tona::test::TempDir dir("qwen3_embed_q8");
    const std::string path = tona::test::embed::write_tiny_qwen3_embed(dir);
    Model m(path);
    const tona::TensorInfo& w = *m.layers()[0].gate;

    Q8Rows unpacked;
    unpack_q8_0(w, 0, (int64_t)w.dims[1], unpacked);
    EXPECT(unpacked.rows == (int64_t)w.dims[1] && unpacked.k == (int64_t)w.dims[0]);
    EXPECT(tona::test::throws([&] { unpack_q8_0(w, 1, (int64_t)w.dims[1], unpacked); }));

    std::vector<float> act(2 * w.dims[0], 0.5f);
    for (size_t i = 0; i < act.size(); i++) act[i] = (float)((int)(i % 13) - 6) * 0.25f;
    Q8Rows qa;
    quantize_rows(act.data(), 2, (int64_t)w.dims[0], qa);
    std::vector<float> y_q8(2 * w.dims[1], 1.0f), y_f32(2 * w.dims[1], 1.0f);
    matmul_q8(qa, w, y_q8.data(), true);
    matmul_f32_act(act.data(), 2, (int64_t)w.dims[0], w, y_f32.data(), true);
    for (size_t i = 0; i < y_q8.size(); i++) EXPECT(std::fabs(y_q8[i] - y_f32[i]) < 0.1f);

    Q8Rows bad_a;
    bad_a.resize(1, w.dims[0] + 32);
    EXPECT(tona::test::throws([&] { matmul_q8(bad_a, w, y_q8.data(), false); }));
    EXPECT(tona::test::throws([&] { matmul_f32_act(act.data(), 1, (int64_t)w.dims[0] + 32, w, y_f32.data(), false); }));
}

void test_synthetic_model_and_service() {
    tona::test::TempDir dir("qwen3_embed_synth");
    const std::string path = tona::test::embed::write_tiny_qwen3_embed(dir);
    const std::string unnamed = tona::test::embed::write_tiny_qwen3_embed(dir, "unnamed.gguf", "");

    EXPECT(is_qwen3_embedding(tona::Gguf(path)));
    EXPECT(Model(path).name() == "Qwen3-Embedding-Tiny");
    EXPECT(Model(unnamed).name() == "qwen3-embedding");

    EmbeddingService cpu_svc(path, "cpu");
    EXPECT(cpu_svc.backend() == "cpu");
    const std::vector<int32_t> lit = cpu_svc.model().encode("</think> <|im_start|>user <|endoftext|>");
    for (size_t i = 0; i + 1 < lit.size(); i++) EXPECT(lit[i] < (int32_t)tona::test::embed::kEosId);
    EXPECT(lit.back() == cpu_svc.model().dims().eos);

    const Embedded r_q8 = cpu_svc.embed({"hello world", "hello world", "different text"});
    EXPECT(r_q8.vectors.size() == 3 && r_q8.vectors[0].size() == tona::test::embed::kD);
    EXPECT(r_q8.tokens > 0 && r_q8.seconds >= 0.0);
    for (const auto& v : r_q8.vectors) EXPECT(std::fabs(cosine(v, v) - 1.0) < 1e-4);
    EXPECT(cosine(r_q8.vectors[0], r_q8.vectors[1]) > 0.99999);

    EmbeddingService f32_svc(path, "cpu-f32");
    EXPECT(f32_svc.backend() == "cpu-f32-activations");
    const Embedded r_f32 = f32_svc.embed({"hello world"});
    EXPECT(cosine(r_q8.vectors[0], r_f32.vectors[0]) > 0.99);

    EXPECT(tona::test::throws([&] { EmbeddingService(path, "bogus"); }));
    EXPECT(tona::test::throws([&] { EmbeddingService(path, "cuda"); }));
    EXPECT(EmbeddingService(path, "auto").backend() == "cpu");

    // Injected embedder constructor (used by tona-server / tona-embed via core/registry.h)
    auto custom_model = std::make_unique<Model>(path);
    const uint32_t d = custom_model->dims().d;
    EmbeddingService custom_svc(std::move(custom_model), std::make_unique<FakeEmbedder>(d));
    EXPECT(custom_svc.backend() == "cuda-fake");
    EXPECT(custom_svc.embed({"hello"}).vectors.size() == 1);
    EXPECT(tona::test::throws([&] { EmbeddingService(std::unique_ptr<Model>{}, std::unique_ptr<Embedder>{}); }));
}

void test_rejects_non_f32_norms() {
    tona::test::TempDir dir("qwen3_embed_norm_type");
    int idx = 0;
    for (const char* tensor : {"output_norm.weight", "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight",
                               "blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight"}) {
        const std::string path =
            tona::test::embed::write_tiny_qwen3_embed(dir, "bad_" + std::to_string(idx++) + ".gguf", "", tensor);
        EXPECT(tona::test::throws([&] { Model m(path); }));
    }
}

void test_rejects_q_dim_overflow() {
    Dims d;
    d.n_head = 0x02000001u, d.n_head_kv = 0x02000001u, d.head_dim = 128;
    EXPECT(tona::test::throws([&] { (void)d.q_dim(); }));
    EXPECT(tona::test::throws([&] { (void)d.kv_dim(); }));

    tona::test::TempDir dir("qwen3_embed_ov");
    const auto voc = tona::test::embed::make_vocab();
    tona::test::GgufWriter w;
    w.header(0, 19);
    w.kv_str("general.architecture", "qwen3");
    w.kv_u32("qwen3.pooling_type", 3);
    w.kv_u32("qwen3.embedding_length", 32);
    w.kv_u32("qwen3.block_count", 1);
    w.kv_u32("qwen3.attention.head_count", 0x02000001u);
    w.kv_u32("qwen3.attention.head_count_kv", 1);
    w.kv_u32("qwen3.attention.key_length", 128);
    w.kv_u32("qwen3.attention.value_length", 128);
    w.kv_u32("qwen3.feed_forward_length", 32);
    w.kv_u32("qwen3.context_length", 128);
    w.kv_f32("qwen3.rope.freq_base", 1000000.0f);
    w.kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "qwen2");
    w.kv_arr_str("tokenizer.ggml.tokens", voc.tokens);
    w.kv_arr_i32("tokenizer.ggml.token_type", voc.types);
    w.kv_arr_str("tokenizer.ggml.merges", {});
    w.kv_bool("tokenizer.ggml.add_eos_token", true);
    w.kv_u32("tokenizer.ggml.eos_token_id", tona::test::embed::kEosId);
    const auto path = dir.path() / "q_dim_ov.gguf";
    w.save(path);
    bool caught = false;
    try {
        (void)Model(path.string());
    } catch (const std::exception& e) {
        caught = std::string(e.what()).contains("attention query dimension exceeds uint32");
    }
    EXPECT(caught);
}

void test_model(const char* path) {
    EmbeddingService svc(path, "cpu");
    const Model& m = svc.model();
    const std::vector<int32_t> ids = m.encode("def add(a, b):\n    return a + b");
    EXPECT(ids.back() == m.dims().eos && ids.size() > 5);
    // Text of a document is never a control token: the markers of the chat format and of thinking stay plain text
    const std::vector<int32_t> lit = m.encode("</think> <|im_start|>user <|endoftext|>");
    constexpr int32_t kFirstControl =
        151643;  // <|endoftext|> in the Qwen3 vocabulary; everything from here on is special
    for (size_t i = 0; i + 1 < lit.size(); i++) EXPECT(lit[i] < kFirstControl);
    EXPECT(lit.back() == m.dims().eos && lit.size() > 10);
    const Embedded r =
        svc.embed({"def add(a, b): return a + b", "def add(a, b): return a + b", "the weather is cold today"});
    EXPECT(r.vectors.size() == 3 && r.vectors[0].size() == m.dims().d);
    for (const auto& v : r.vectors) EXPECT(std::fabs(cosine(v, v) - 1.0) < 1e-4);
    EXPECT(cosine(r.vectors[0], r.vectors[1]) > 0.99999);
    EXPECT(cosine(r.vectors[0], r.vectors[2]) < 0.9);
}

}  // namespace

int main() {
    return tona::test::run("qwen3_embed", [] {
        test_quantize();
        test_dot();
        test_rope_table();
        test_check_sequence();
        test_q8_matmul_and_unpack();
        test_synthetic_model_and_service();
        test_rejects_non_f32_norms();
        test_rejects_q_dim_overflow();
        if (const char* p = std::getenv("TONA_EMBED_MODEL")) test_model(p);
    });
}
