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
};

struct Loaded {
    Gguf text, vision;
    TextHparams th;
    VisionHparams vh;
    TextWeights tw;
    VisionWeights vw;
    Loaded(const Files& f) : text(f.text.string()), vision(f.vision.string()) {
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
    const std::vector<float> feats = ref::encode_image(img, m.vh, m.vw, threads);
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
    const std::vector<float> feats = ref::encode_image(img, m.vh, m.vw, threads);
    const SpecialTokens sp = find_special_tokens(tok);
    const Prompt p = build_prompt(tok, sp, "You are a helpful assistant.", user, img.grid_h / 2, img.grid_w / 2);
    check(static_cast<int>(p.ids.size()) == ref.prompt_tokens, std::string(name) + ": prompt length");
    ref::LmOracle lm(m.th, m.tw, threads);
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

}  // namespace

int main() {
    const fs::path root = fs::path(__FILE__).parent_path() / "../../../../work/models/mineru-2.5-pro";
    const fs::path vision = root / "MinerU2.5-Pro-2605-1.2B.mmproj-f16.gguf";
    // The F16 text file holds the BF16 weights without rounding loss, so it must agree with the reference to float
    // accumulation error; Q8_0 adds the rounding of the weights to 8 bits.
    const Files files[] = {{root / "MinerU2.5-Pro-2605-1.2B.f16.gguf", vision, "f16", 5e-3f},
                           {root / "MinerU2.5-Pro-2605-1.2B.Q8_0.gguf", vision, "q8_0", 0.25f}};
    if (!fs::exists(vision)) {
        std::printf("mineru_parity: model files not present, skipped\n");
        return 0;
    }
    for (const Files& f : files) {
        if (!fs::exists(f.text)) continue;
        const Loaded m(f);
        const Tokenizer tok(m.text);
        vision_parity(m, f, 8);
        generate_parity(m, tok, f, {"layout", 336, 448, "\nLayout Detection:", test::kLayoutParity}, 8);
        generate_parity(m, tok, f, {"text", 448, 112, "\nText Recognition:", test::kTextParity}, 8);
    }
    if (g_failures == 0) std::printf("mineru_parity: ok\n");
    return g_failures == 0 ? 0 : 1;
}
