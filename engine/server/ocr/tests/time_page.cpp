// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Development tool: reads one page image through the whole pipeline on the CPU path and prints, per model call, the
// seconds of the vision encoder, of the prompt pass and of the token steps.
//   mineru_time <text.gguf> <mmproj.gguf> <page.png> <threads> [out.md]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "gguf/gguf.h"
#include "gguf/tokenizer.h"
#include "media/image/image_decode.h"
#include "models/mineru/fast_ops.h"
#include "models/mineru/generate.h"
#include "models/mineru/hparams.h"
#include "models/mineru/oracle_engine.h"
#include "models/mineru/page_reader.h"
#include "models/mineru/sampler.h"

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Totals {
    double vision = 0, prefill = 0, decode = 0;
    long calls = 0, image_rows = 0, prompt_tokens = 0, steps = 0;
};

class TimedEngine final : public tona::mineru::Engine {
public:
    TimedEngine(std::unique_ptr<tona::mineru::Engine> inner, Totals& t) : inner_(std::move(inner)), t_(t) {}
    std::vector<float> encode_image(const tona::mineru::PreparedImage& img, const std::atomic<bool>* c) override {
        const auto t0 = Clock::now();
        auto r = inner_->encode_image(img, c);
        t_.vision += since(t0);
        ++t_.calls;
        t_.image_rows += static_cast<long>(img.grid_h) * img.grid_w;
        return r;
    }
    void reset() override { (*inner_).reset(); }
    void embed(int32_t tok, float* out) const override { inner_->embed(tok, out); }
    const std::vector<float>& forward(const float* e, int n, const tona::mineru::Pos3* p) override {
        const auto t0 = Clock::now();
        const auto& r = inner_->forward(e, n, p);
        (n > 1 ? t_.prefill : t_.decode) += since(t0);
        if (n > 1) {
            t_.prompt_tokens += n;
        } else {
            ++t_.steps;
        }
        return r;
    }
    int context_length() const override { return inner_->context_length(); }

private:
    std::unique_ptr<tona::mineru::Engine> inner_;
    Totals& t_;
};

class Reader final : public tona::mineru::BlockReader {
public:
    explicit Reader(tona::mineru::GenerateContext ctx) : ctx_(ctx) {}
    std::string read(const tona::mineru::Rgb& image, const std::string& prompt, int max_new) override {
        tona::mineru::GenerateRequest req;
        req.image = {image.data.data(), image.width, image.height};
        req.prompt = prompt;
        req.max_tokens = max_new;
        req.sampling.no_repeat_ngram_size = tona::mineru::kNoRepeatNgramSize;
        const auto r = tona::mineru::run_generate(ctx_, req);
        std::printf("call %2d %-22s image %dx%d -> %4d image tokens, %4d prompt, %4d new\n", ++n_,
                    prompt.substr(1).c_str(), image.width, image.height, r.image_tokens, r.prompt_tokens, r.new_tokens);
        return r.text;
    }

private:
    tona::mineru::GenerateContext ctx_;
    int n_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: mineru_time text.gguf mmproj.gguf page.png threads [out.md]\n");
        return 2;
    }
    using namespace tona;
    const Gguf text(argv[1]), proj(argv[2]);
    const auto thp = mineru::read_text_hparams(text);
    const auto vhp = mineru::read_vision_hparams(proj);
    const auto tw = mineru::bind_text(text, thp);
    const auto vw = mineru::bind_vision(proj, vhp);
    const Tokenizer tok(text);
    const auto sp = mineru::find_special_tokens(tok);
    Totals tot;
    TimedEngine eng(mineru::make_oracle_engine(thp, tw, vhp, vw, static_cast<int>(std::strtol(argv[4], nullptr, 10)),
                                               mineru::fast::kernels()),
                    tot);
    std::ifstream f(argv[3], std::ios::binary);
    const std::string bytes{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    auto img = vision::decode_image(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), {});
    const mineru::Rgb page{img.w, img.h, std::move(img.rgb)};
    Reader reader({eng, tok, sp, vhp, thp.n_embd});
    const auto t0 = Clock::now();
    const auto reading = mineru::read_page(page, reader);
    std::printf("page %dx%d: %zu blocks, %.2f s total\n", page.width, page.height, reading.blocks.size(), since(t0));
    std::printf("vision %.2f s (%ld calls, %ld patches), prompt pass %.2f s (%ld tokens), token steps %.2f s (%ld)\n",
                tot.vision, tot.calls, tot.image_rows, tot.prefill, tot.prompt_tokens, tot.decode, tot.steps);
    if (argc > 5) std::ofstream(argv[5]) << reading.markdown;
    return 0;
}
