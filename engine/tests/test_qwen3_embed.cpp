// Arithmetic of the Qwen3 embedder without a model: Q8_0 quantization against values worked out by hand, the block dot
// against a double-precision sum, the RoPE table and the input checks. With TONA_EMBED_MODEL set (the Q8_0 GGUF) the
// real model is also checked: tokenization of fixed texts and the properties of the vectors (unit length, the same
// vector for the same text, a text closer to itself than to another).
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "models/qwen3_embed/embedder.h"
#include "models/qwen3_embed/q8.h"
#include "models/qwen3_embed/service.h"
#include "tests/test_support.h"

namespace {

using namespace tona::qwen3_embed;

void test_quantize() {
    // amax 12.7 -> d = 0.1 (F16: 0.0999756), id = 1 / d; 12.7 * id rounds to 127, -6.35 to -64 (half away from zero)
    std::vector<float> x(32, 0.0f);
    x[0] = 12.7f, x[1] = -6.35f, x[2] = 0.04f;
    Q8Rows q;
    quantize_rows(x.data(), 1, 32, q);
    EXPECT(q.rows == 1 && q.k == 32 && q.d.size() == 1);
    EXPECT(std::fabs(q.d[0] - 0.0999756f) < 1e-6f);
    EXPECT(q.q[0] == 127);
    EXPECT(q.q[1] == -64);
    EXPECT(q.q[2] == 0);
    // a block of zeros: scale 0, no division by zero
    std::vector<float> z(32, 0.0f);
    quantize_rows(z.data(), 1, 32, q);
    EXPECT(q.d[0] == 0.0f && q.q[5] == 0);
}

void test_dot() {
    std::vector<int8_t> a(64), w(64);
    for (int i = 0; i < 64; i++) a[(size_t)i] = (int8_t)(i - 20), w[(size_t)i] = (int8_t)(3 * (i % 7) - 9);
    const float da[2] = {0.5f, 0.25f}, dw[2] = {0.125f, 2.0f};
    double want = 0;
    for (int b = 0; b < 2; b++) {
        int s = 0;
        for (int j = 0; j < 32; j++) s += a[(size_t)(b * 32 + j)] * w[(size_t)(b * 32 + j)];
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
        if (const char* p = std::getenv("TONA_EMBED_MODEL")) test_model(p);
    });
}
