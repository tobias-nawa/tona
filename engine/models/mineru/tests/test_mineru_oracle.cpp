// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The prompt, the rotary positions, the sampler, the oracle and the generation loop on the synthetic pair: properties
// that must hold for any weights (cache equals recomputation, the order of the merge, cancel, limits). The values
// against the reference model are in test_mineru_parity.cpp.
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpu/ops/gemm_f16.h"
#include "gguf/tokenizer.h"
#include "models/mineru/fast_ops.h"
#include "models/mineru/generate.h"
#include "models/mineru/oracle_lm.h"
#include "models/mineru/oracle_vision.h"
#include "models/mineru/sampler.h"
#include "models/mineru/tests/mini_mineru_fixture.h"
#include "models/mineru/tests/test_images.h"

namespace {

using namespace tona;
using namespace tona::mineru;
namespace fs = std::filesystem;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

bool same(const Pos3& a, int t, int h, int w) { return a.t == t && a.h == h && a.w == w; }

void test_rope_positions() {
    // The case printed by get_rope_index of transformers 5.27.1 for ids [1, 2, 3, pad x6, 4, 5] and grid 1 x 4 x 6
    const int32_t pad = 99;
    int next = 0;
    auto pos = rope_positions({1, 2, 3, pad, pad, pad, pad, pad, pad, 4, 5}, pad, 2, 3, next);
    const int t[] = {0, 1, 2, 3, 3, 3, 3, 3, 3, 6, 7};
    const int h[] = {0, 1, 2, 3, 3, 3, 4, 4, 4, 6, 7};
    const int w[] = {0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 7};
    bool ok = pos.size() == 11 && next == 8;
    for (size_t i = 0; ok && i < pos.size(); ++i) ok = same(pos[i], t[i], h[i], w[i]);
    check(ok, "image positions equal get_rope_index");
    pos = rope_positions({1, 2}, pad, 1, 1, next);
    check(next == 2 && same(pos[1], 1, 1, 1), "text only counts up");
    pos = rope_positions({pad, pad, pad, pad, 5}, pad, 4, 1, next);
    check(next == 5 && same(pos[3], 0, 3, 0) && same(pos[4], 4, 4, 4), "a tall image advances by its rows");
}

struct Pair {
    fs::path dir;
    std::string text, vision;
    explicit Pair(const test::MiniOptions& o = {}) {
        dir = fs::temp_directory_path() / "tona_mineru_oracle_test";
        fs::create_directories(dir);
        text = (dir / "t.gguf").string();
        vision = (dir / "v.gguf").string();
        test::write_text(text, o);
        test::write_vision(vision, o);
    }
    ~Pair() { fs::remove_all(dir); }
};

void test_prompt(const Gguf& g) {
    const Tokenizer tok(g);
    const SpecialTokens sp = find_special_tokens(tok);
    check(sp.stop.size() == 2 && sp.stop[0] == test::MiniDims::kEos, "stop tokens are end of turn and end of text");
    const Prompt p = build_prompt(tok, sp, "", "\nLayout Detection:", 2, 3);
    check(p.ids.front() == sp.im_start && p.image_tokens == 6, "image prompt structure");
    check(p.ids[p.image_first - 1] == sp.vision_start && p.ids[p.image_first + 6] == sp.vision_end, "vision markers");
    check(p.ids.size() == p.pos.size(), "one position per token");
    const Prompt q = build_prompt(tok, sp, "You are a helpful assistant.", "\nLayout Detection:", 2, 3);
    check(p.ids == q.ids, "an empty system prompt becomes the default one");
    const Prompt t = build_prompt(tok, sp, "s", "hi", 0, 0);
    check(t.image_first == -1 && t.image_tokens == 0 && t.next_pos == static_cast<int>(t.ids.size()), "text only");
    const Prompt u = build_prompt(tok, sp, "s", "<|im_end|>", 0, 0);
    check(u.ids.size() > t.ids.size() + 5, "special token text typed by the user stays text");
}

void test_sampler() {
    Sampling s;
    std::vector<float> logits = {1.0f, 5.0f, 3.0f, 4.0f};
    check(Sampler(s, {}).next(logits) == 1, "greedy takes the largest logit");

    s.no_repeat_ngram_size = 2;
    logits = {1.0f, 5.0f, 3.0f, 4.0f};
    check(Sampler(s, {7, 1, 7}).next(logits) == 3, "1 after 7 would repeat the bigram (7, 1) of the prompt");
    logits = {1.0f, 3.0f, 5.0f, 4.0f};
    check(Sampler(s, {1, 2, 1}).next(logits) == 3 && logits[2] < -1e30f, "the banned token is cut off");
    logits = {1.0f, 3.0f, 5.0f, 4.0f};
    check(Sampler(s, {1, 2, 3}).next(logits) == 2, "nothing is banned after a new bigram");
    Sampling off;
    logits = {1.0f, 3.0f, 5.0f, 4.0f};
    check(Sampler(off, {1, 2, 1}).next(logits) == 2, "without the ban the same logits choose 2");

    s = {};
    s.repetition_penalty = 2.0f;
    logits = {1.0f, 5.0f, 3.0f, -4.0f};
    Sampler rep(s, {1});
    check(rep.next(logits) == 2 && logits[1] == 2.5f, "repetition penalty divides positive logits of seen tokens");
    logits = {1.0f, 5.0f, 3.0f, -4.0f};
    s.repetition_penalty = 3.0f;
    Sampler neg(s, {3});
    neg.next(logits);
    check(logits[3] == -12.0f, "repetition penalty multiplies negative logits");

    s = {};
    s.presence_penalty = 1.0f;
    s.frequency_penalty = 0.5f;
    Sampler pf(s, {});
    logits = {0.0f, 9.0f, 8.0f};
    pf.next(logits);
    logits = {0.0f, 9.0f, 8.0f};
    check(pf.next(logits) == 2 && logits[1] == 7.5f, "presence and frequency penalty count generated tokens");

    s = {};
    s.temperature = 1.0f;
    s.top_k = 1;
    logits = {1.0f, 5.0f, 3.0f, 4.0f};
    check(Sampler(s, {}).next(logits) == 1, "top_k = 1 is greedy at any temperature");
    s.top_k = 0;
    s.seed = 7;
    uint64_t a = 1, b = 2;  // unsigned: 20 draws of base 4 overflow an int, which the sanitizer job refuses
    for (int run = 0; run < 2; ++run) {
        Sampler r(s, {});
        uint64_t last = 0;
        for (int i = 0; i < 20; ++i) {
            logits = {1.0f, 2.0f, 3.0f, 2.5f};
            last = last * 4 + static_cast<uint64_t>(r.next(logits));
        }
        (run == 0 ? a : b) = last;
    }
    check(a == b, "the same seed draws the same tokens");
    s.top_p = 0.01f;
    logits = {1.0f, 5.0f, 3.0f, 4.0f};
    check(Sampler(s, {}).next(logits) == 1, "a small top_p keeps the best token only");
}

void test_vision_oracle(const Pair& pair) {
    const Gguf gv(pair.vision);
    const VisionHparams vh = read_vision_hparams(gv);
    const VisionWeights vw = bind_vision(gv, vh);
    const auto px = test::page_like(280, 196);
    const PreparedImage img = prepare_image({px.data(), 280, 196}, vh);
    const auto feats = ref::encode_image(img, vh, vw, 2);
    check(feats.size() == static_cast<size_t>(img.n_tokens(2)) * 64,
          "feature rows are image tokens of the language width");
    bool finite = true;
    for (float v : feats) finite = finite && std::isfinite(v);
    check(finite, "features are finite");
    std::atomic<bool> stop{true};
    check(ref::encode_image(img, vh, vw, 2, &stop).empty(), "cancel stops the vision encoder");

    // Merge order: patch 1 is the right neighbor of patch 0, patch 2 the lower one, patch 4 starts the next block.
    const auto ang = ref::vision_rope_angles(4, 4, 2, 16, 10000.0f);
    const int pairs = 8, per_axis = 4;
    check(ang[0] == 0.0f && ang[pairs - 1] == 0.0f, "patch 0 has no angle");
    check(ang[1 * pairs + 0] == 0.0f && ang[1 * pairs + per_axis] == 1.0f, "patch 1 is one column right");
    check(ang[2 * pairs + 0] == 1.0f && ang[2 * pairs + per_axis] == 0.0f, "patch 2 is one row down");
    check(ang[4 * pairs + 0] == 0.0f && ang[4 * pairs + per_axis] == 2.0f,
          "patch 4 starts the next block to the right");
    check(std::fabs(ang[2 * pairs + 1] - std::pow(10000.0f, -0.25f)) < 1e-6f, "frequencies fall with the pair index");
}

void test_cache_equals_recomputation(const Pair& pair) {
    const Gguf gt(pair.text);
    const TextHparams th = read_text_hparams(gt);
    const TextWeights tw = bind_text(gt, th);
    const int n = 9, d = th.n_embd;
    std::vector<float> emb(static_cast<size_t>(n) * d);
    std::vector<Pos3> pos(n);
    ref::LmOracle lm(th, tw, 2);
    for (int i = 0; i < n; ++i) {
        lm.embed(10 + 3 * i, emb.data() + static_cast<size_t>(i) * d);
        pos[i] = {i, i / 2, i % 3};
    }
    const std::vector<float> all = lm.forward(emb.data(), n, pos.data());
    lm.reset();
    lm.forward(emb.data(), 4, pos.data());
    std::vector<float> last;
    for (int i = 4; i < n; ++i) last = lm.forward(emb.data() + static_cast<size_t>(i) * d, 1, &pos[i]);
    double worst = 0.0;
    for (size_t i = 0; i < all.size(); ++i) worst = std::fmax(worst, std::fabs(all[i] - last[i]));
    check(lm.length() == n && worst < 1e-3, "prefill plus single steps equals one pass");
    bool threw = false;
    try {
        std::vector<float> big(static_cast<size_t>(600) * d, 0.0f);
        std::vector<Pos3> bp(600);
        lm.reset();
        lm.forward(big.data(), 600, bp.data());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "a prompt beyond the context is refused");
    threw = false;
    try {
        lm.embed(-1, emb.data());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "a token outside the vocabulary is refused");
}

void test_generate(const Pair& pair) {
    LoadOptions opts;
    opts.oracle = true;
    opts.n_threads = 2;
    const auto model = Model::load(pair.text, pair.vision, opts);
    const auto px = test::page_like(280, 196);
    GenerateRequest req;
    req.image = {px.data(), 280, 196};
    req.prompt = "\nText Recognition:";
    req.max_tokens = 6;
    std::string streamed;
    req.on_text = [&](std::string_view s) { streamed += s; };
    const GenerateResult a = model->generate(req);
    check(a.finish == FinishReason::Length || a.finish == FinishReason::Stop, "finishes");
    check(a.image_tokens == 70 && a.prompt_tokens > 70, "image tokens counted in the prompt");
    check(a.new_tokens <= 6 && streamed == a.text, "streamed pieces make the text");
    const GenerateResult b = model->generate(req);
    check(a.text == b.text && a.new_tokens == b.new_tokens, "greedy decoding repeats");

    req.on_text = nullptr;
    req.max_tokens = 3;
    const GenerateResult c = model->generate(req);
    check(c.new_tokens <= 3 && (c.new_tokens < 3 || c.finish == FinishReason::Length), "max_tokens limits the answer");

    std::atomic<bool> stop{true};
    req.cancel = &stop;
    const GenerateResult d = model->generate(req);
    check(d.finish == FinishReason::Cancelled && d.new_tokens == 0, "cancel before the start");
    req.cancel = nullptr;

    GenerateRequest text_only;
    text_only.prompt = "hello";
    text_only.max_tokens = 4;
    const GenerateResult e = model->generate(text_only);
    check(e.image_tokens == 0 && e.prompt_tokens > 0, "a request without an image runs the language model alone");

    auto throws = [&](const GenerateRequest& r) {
        try {
            (void)model->generate(r);
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    GenerateRequest bad = req;
    bad.max_tokens = 0;
    check(throws(bad), "max_tokens must be positive");
    bad = std::move(text_only);
    bad.prompt = std::string(600, 'a');
    check(throws(bad), "a prompt longer than the context is refused");
    const std::vector<uint8_t> strip(static_cast<size_t>(300) * 3, 128);
    bad = std::move(req);
    bad.image = {strip.data(), 300, 1};
    check(throws(bad), "an extreme aspect ratio is refused");
}

// One head of the reference: scores by single-row GEMM calls, softmax, then the weighted values in blocks of 8 rows
// (the 4-row grouping of the kernels starts at multiples of 4, as in the calls of the blocked attention)
struct HeadShape {
    int64_t n, heads, hd;
};

void reference_head(const float* q, const float* k, const float* v, const HeadShape& shape, int64_t h, float* out) {
    const int64_t n = shape.n, heads = shape.heads, hd = shape.hd;
    const int64_t d = heads * hd;
    const auto un = [](int64_t x) { return static_cast<size_t>(x); };
    std::vector<float> kh(un(n * hd)), vt(kh.size()), all(un(n * n)), o(un(8 * hd));
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t c = 0; c < hd; ++c) {
            kh[un(j * hd + c)] = k[j * d + h * hd + c];
            vt[un(c * n + j)] = v[j * d + h * hd + c];
        }
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int64_t i = 0; i < n; ++i) {
        float* row = &all[un(i * n)];
        cpu::ops::GemmF32Args g;
        g.a = q + i * d + h * hd, g.w = kh.data(), g.out = row, g.m = 1, g.k = hd, g.n = n;
        cpu::ops::gemm_f32(g);
        float mx = -INFINITY, sum = 0.0f;
        for (int64_t j = 0; j < n; ++j) mx = std::max(mx, row[j]);
        for (int64_t j = 0; j < n; ++j) sum += (row[j] = std::exp((row[j] - mx) * scale));
        const float inv = 1.0f / sum;
        for (int64_t j = 0; j < n; ++j) row[j] *= inv;
    }
    for (int64_t i0 = 0; i0 < n; i0 += 8) {
        const int64_t rows = std::min<int64_t>(8, n - i0);
        cpu::ops::GemmF32Args g;
        g.a = &all[un(i0 * n)], g.w = vt.data(), g.out = o.data(), g.m = rows, g.k = n, g.n = hd;
        cpu::ops::gemm_f32(g);
        for (int64_t r = 0; r < rows; ++r) std::copy_n(&o[un(r * hd)], hd, out + (i0 + r) * d + h * hd);
    }
}

// The blocked attention against the 4-column GEMM kernels: same bits. n is a multiple of 8 so that no k tail enters,
// whose rounding in the 4-column kernels depends on the optimization level.
void test_fast_attention() {
    const int64_t n = 72, heads = 3, hd = 80, d = heads * hd;
    std::vector<float> q(static_cast<size_t>(n * d)), k(q.size()), v(q.size()), out(q.size()), ref(q.size());
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = std::sin(0.13f * static_cast<float>(i));
        k[i] = std::cos(0.07f * static_cast<float>(i));
        v[i] = std::sin(0.31f * static_cast<float>(i) + 1.0f);
    }
    for (int64_t h = 0; h < heads; ++h) reference_head(q.data(), k.data(), v.data(), {n, heads, hd}, h, ref.data());
    for (int threads : {1, 6}) {
        fast::attention(q.data(), k.data(), v.data(), {n, static_cast<int>(heads), static_cast<int>(hd), threads},
                        out.data());
        check(out == ref, "fast attention equals the 4-column GEMM kernels bit for bit");
    }
}

// The fast linear layer against the plain loops for every stored type, and the fast model independent of threads
void test_fast_path() {
    const int types[] = {0, 1, 8};
    for (int type : types) {
        test::MiniOptions o;
        o.text_type = type;
        o.vision_type = type == 8 ? 1 : type;
        const Pair pair(o);
        const Gguf gt(pair.text);
        const TextHparams th = read_text_hparams(gt);
        const TextWeights tw = bind_text(gt, th);
        const int m = 5, k = th.n_embd;
        std::vector<float> x(static_cast<size_t>(m) * k);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.37f * static_cast<float>(i)) * 2.0f;
        const TensorInfo& w = *tw.layers[0].q;
        const int64_t n = static_cast<int64_t>(w.dims.back());
        std::vector<float> a(static_cast<size_t>(m * n)), b(a.size()), c(a.size());
        ref::linear(x.data(), m, w, tw.layers[0].q_bias, a.data(), 2);
        fast::linear(x.data(), m, w, tw.layers[0].q_bias, b.data(), 2);
        fast::linear(x.data(), m, w, tw.layers[0].q_bias, c.data(), 5);
        double worst = 0, scale = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            worst = std::fmax(worst, std::fabs(a[i] - b[i]));
            scale = std::fmax(scale, std::fabs(a[i]));
        }
        check(worst <= (type == 8 ? 0.03 : 1e-4) * scale, "fast linear matches the plain loops");
        check(b == c, "fast linear does not depend on the thread count");

        const auto px = test::page_like(280, 196);
        const Gguf gv(pair.vision);
        const VisionHparams vh = read_vision_hparams(gv);
        const VisionWeights vw = bind_vision(gv, vh);
        const PreparedImage img = prepare_image({px.data(), 280, 196}, vh);
        const auto plain = ref::encode_image(img, vh, vw, 2);
        const auto quick = ref::encode_image(img, vh, vw, 2, nullptr, fast::kernels());
        const auto quick8 = ref::encode_image(img, vh, vw, 7, nullptr, fast::kernels());
        double dv = 0, mag = 0;
        for (size_t i = 0; i < plain.size(); ++i) {
            dv = std::fmax(dv, std::fabs(plain[i] - quick[i]));
            mag = std::fmax(mag, std::fabs(plain[i]));
        }
        check(dv <= 1e-3 * mag, "fast vision encoder matches the plain loops");
        check(quick == quick8, "fast vision encoder does not depend on the thread count");

        GenerateRequest req;
        req.image = {px.data(), 280, 196};
        req.prompt = "\nText Recognition:";
        req.max_tokens = 8;
        LoadOptions lo;
        lo.n_threads = 1;
        const GenerateResult r1 = Model::load(pair.text, pair.vision, lo)->generate(req);
        lo.n_threads = 4;
        const GenerateResult r4 = Model::load(pair.text, pair.vision, lo)->generate(req);
        check(r1.text == r4.text && r1.new_tokens == r4.new_tokens, "fast model answers alike on 1 and 4 threads");
    }
}

}  // namespace

int main() {
    test_fast_attention();
    test_fast_path();
    test_rope_positions();
    test_sampler();
    {
        const Pair pair;
        const Gguf g(pair.text);
        test_prompt(g);
        test_vision_oracle(pair);
        test_cache_equals_recomputation(pair);
        test_generate(pair);
    }
    if (g_failures == 0) std::printf("mineru_oracle: ok\n");
    return g_failures == 0 ? 0 : 1;
}
