// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The FP32 oracle against the transformers reference (FP32 compute from the original BF16 weights) on the real model:
// vision features of a small page, and for a layout and a text prompt the first 16 greedy tokens and the top logits of
// each step (the reference tokens are fed back, so a difference in one step cannot hide in the next). Skipped when the
// GGUF files are not under work/models/mineru-2.5-pro/.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>

#include "gguf/tokenizer.h"
#include "models/mineru/fast_ops.h"
#include "models/mineru/oracle_lm.h"
#include "models/mineru/oracle_vision.h"
#include "models/mineru/prompt.h"
#include "models/mineru/tests/parity_fixture.h"
#include "models/mineru/tests/test_images.h"

namespace {

using namespace tona;
using namespace tona::mineru;
namespace fs = std::filesystem;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++g_failures;
    }
}

struct Files {
    fs::path text, vision;
    std::string label;
    float logit_tol;  // largest accepted difference of a top-8 logit
    ref::Kernels kernels;
};

struct Loaded {
    Gguf text, vision;
    TextHparams th;
    VisionHparams vh;
    TextWeights tw;
    VisionWeights vw;
    explicit Loaded(const Files& f) : text(f.text.string()), vision(f.vision.string()) {
        th = read_text_hparams(text);
        vh = read_vision_hparams(vision);
        tw = bind_text(text, th);
        vw = bind_vision(vision, vh);
    }
};

void vision_parity(const Loaded& m, const Files& f, int threads) {
    const test::VisionParity& ref = test::kVisionParity;
    const auto px = test::page_like(280, 196);
    const PreparedImage img = prepare_image({px.data(), 280, 196}, m.vh);
    check(img.grid_h == ref.grid_h && img.grid_w == ref.grid_w, "vision grid");
    const std::vector<float> feats = ref::encode_image(img, m.vh, m.vw, threads, nullptr, f.kernels);
    double sum = 0, sq = 0, worst = 0;
    for (float v : feats) {
        sum += v;
        sq += static_cast<double>(v) * v;
    }
    for (const test::ParitySample& s : ref.samples)
        worst = std::max<double>(worst, std::fabs(feats[s.index] - s.value));
    std::printf("%s vision: sum %.6g (ref %.6g), sum sq %.6g (ref %.6g), worst sampled diff %.3g\n", f.label.c_str(),
                sum, ref.sum, sq, ref.sum_sq, worst);
    check(std::fabs(sum - ref.sum) < 2e-3 * std::sqrt(ref.sum_sq) + 1e-2, f.label + ": vision feature sum");
    check(std::fabs(sq / ref.sum_sq - 1.0) < 1e-3, f.label + ": vision feature energy");
    check(worst < 2e-2, f.label + ": sampled vision features");
}

struct PromptCase {
    const char* name;
    int w, h;
    const char* user;
    const test::GenerateParity& ref;
};

void generate_parity(const Loaded& m, const Tokenizer& tok, const Files& f, const PromptCase& c, int threads) {
    const char* name = c.name;
    const int w = c.w, h = c.h;
    const char* user = c.user;
    const test::GenerateParity& ref = c.ref;
    const auto px = test::page_like(w, h);
    const PreparedImage img = prepare_image({px.data(), w, h}, m.vh);
    const std::vector<float> feats = ref::encode_image(img, m.vh, m.vw, threads, nullptr, f.kernels);
    const SpecialTokens sp = find_special_tokens(tok);
    const Prompt p = build_prompt(tok, sp, "You are a helpful assistant.", user, img.grid_h / 2, img.grid_w / 2);
    check(static_cast<int>(p.ids.size()) == ref.prompt_tokens, std::string(name) + ": prompt length");
    ref::LmOracle lm(m.th, m.tw, threads, f.kernels);
    const size_t d = m.th.n_embd;
    std::vector<float> emb(p.ids.size() * d);
    for (size_t i = 0; i < p.ids.size(); ++i) lm.embed(p.ids[i], emb.data() + i * d);
    std::copy(feats.begin(), feats.end(), emb.begin() + static_cast<std::ptrdiff_t>(p.image_first * d));
    std::vector<float> logits = lm.forward(emb.data(), static_cast<int>(p.ids.size()), p.pos.data());
    int pos = p.next_pos, top1_misses = 0;
    double worst = 0.0;
    std::vector<float> row(d);
    for (int step = 0; step < test::kParitySteps; ++step) {
        // The reference ran with min_new_tokens = 16, which keeps the stop tokens out of the choice
        std::vector<float> choice = logits;
        for (int32_t s : sp.stop) choice[s] = -INFINITY;
        const int32_t best = static_cast<int32_t>(std::max_element(choice.begin(), choice.end()) - choice.begin());
        top1_misses += best != ref.tokens[step];
        for (const test::TopLogit& t : ref.top[step])
            worst = std::max<double>(worst, std::fabs(logits[t.id] - t.value));
        lm.embed(ref.tokens[step], row.data());
        const Pos3 q{pos, pos, pos};
        ++pos;
        if (step + 1 < test::kParitySteps) logits = lm.forward(row.data(), 1, &q);
    }
    std::printf("%s %s: top-1 misses %d of %d, worst top-8 logit difference %.3g\n", f.label.c_str(), name, top1_misses,
                test::kParitySteps, worst);
    check(top1_misses == 0, f.label + " " + name + ": top-1 on every step");
    check(worst <= f.logit_tol, f.label + " " + name + ": logits within the tolerance");
}

// The whole pipeline through Model: the answer does not depend on the thread count, and with F16 weights the fast path
// writes what the oracle writes.
void model_runs(const Files& f16, const Files& q8) {
    const auto px = test::page_like(448, 112);
    GenerateRequest req;
    req.image = {px.data(), 448, 112};
    req.prompt = "\nText Recognition:";
    req.max_tokens = 24;
    req.sampling.no_repeat_ngram_size = 100;
    auto run = [&](const Files& f, int threads, bool oracle) {
        LoadOptions o;
        o.n_threads = threads;
        o.oracle = oracle;
        return Model::load(f.text.string(), f.vision.string(), o)->generate(req);
    };
    for (const Files* f : {&f16, &q8}) {
        if (!fs::exists(f->text)) continue;
        const GenerateResult a = run(*f, 3, false), b = run(*f, 8, false);
        std::printf("%s model run: %d tokens, '%s'\n", f->label.c_str(), a.new_tokens, a.text.c_str());
        check(a.text == b.text && a.new_tokens == b.new_tokens, f->label + ": answer independent of the thread count");
        check(a.new_tokens > 0, f->label + ": the model answers");
    }
    if (fs::exists(f16.text)) {
        const GenerateResult a = run(f16, 8, false), o = run(f16, 8, true);
        check(a.text == o.text, "f16: fast path and oracle write the same text");
    }
}

}  // namespace

int main() {
    const fs::path root = fs::path(__FILE__).parent_path() / "../../../../work/models/mineru-2.5-pro";
    const fs::path vision = root / "MinerU2.5-Pro-2605-1.2B.mmproj-f16.gguf";
    // The F16 text file holds the BF16 weights without rounding loss, so it must agree with the reference to float
    // accumulation error; Q8_0 adds the rounding of the weights to 8 bits.
    const fs::path f16 = root / "MinerU2.5-Pro-2605-1.2B.f16.gguf", q8 = root / "MinerU2.5-Pro-2605-1.2B.Q8_0.gguf";
    const ref::Kernels plain, quick = fast::kernels();
    // Rounding of the weights to 8 bits (Q8_0 text) and of the activations (fast path on Q8_0) set the larger bounds.
    const Files files[] = {{f16, vision, "oracle f16", 5e-3f, plain},
                           {q8, vision, "oracle q8_0", 0.25f, plain},
                           {f16, vision, "fast f16", 5e-3f, quick},
                           {q8, vision, "fast q8_0", 0.3f, quick}};
    if (!fs::exists(vision)) {
        std::printf("mineru_parity: model files not present, skipped\n");
        return 77;  // ctest SKIP_RETURN_CODE: a skip, not a pass
    }
    for (const Files& f : files) {
        if (!fs::exists(f.text)) continue;
        const Loaded m(f);
        const Tokenizer tok(m.text);
        vision_parity(m, f, 8);
        generate_parity(m, tok, f, {"layout", 336, 448, "\nLayout Detection:", test::kLayoutParity}, 8);
        generate_parity(m, tok, f, {"text", 448, 112, "\nText Recognition:", test::kTextParity}, 8);
    }
    model_runs({f16, vision, "f16", 0, plain}, {q8, vision, "q8_0", 0, plain});
    if (g_failures == 0) std::printf("mineru_parity: ok\n");
    return g_failures == 0 ? 0 : 1;
}
