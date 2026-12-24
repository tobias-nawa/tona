// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One page through the page reader twice, on the CPU path and on the GPU (the Metal entry of the registry), with the
// time of each stage on the GPU (the CUDA twin: backends/cuda/tools/tona_reader_cuda.cu):
//   tona-reader-metal <text.gguf> <mmproj.gguf> <in.rgb> <w> <h> <prompt> <max_tokens> <threads>
// Exit 0 when both texts are equal, 1 when they differ (the first differing places are printed), 2 on a usage error.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "backends/metal/metal.h"
#include "core/registry.h"
#include "models/mineru/gpu_reader.h"
#include "models/mineru/mineru_model.h"
#include "models/mineru/oracle_vision.h"

namespace {

using Clock = std::chrono::steady_clock;
using namespace tona::mineru;

struct Stage {
    double tower_s = 0, text_s = 0;
    int tower_calls = 0, text_calls = 0;
    bool compare_tower = false;  // the first small tower call is also computed by the oracle on the CPU
    int threads = 1;
};

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// The oracle takes pixel rows [c, t, y, x]; a still image repeats its frame, so the first-frame rows are doubled
PreparedImage oracle_input(const TowerImage& im, const VisionHparams& hp) {
    PreparedImage p;
    p.grid_h = im.grid_h, p.grid_w = im.grid_w;
    const size_t frame = static_cast<size_t>(hp.patch) * hp.patch, n = static_cast<size_t>(im.grid_h) * im.grid_w;
    p.pixels.resize(n * 3 * hp.temporal * frame);
    for (size_t r = 0; r < n; ++r)
        for (int c = 0; c < 3; ++c)
            for (int t = 0; t < hp.temporal; ++t)
                std::copy_n(&im.patches[(r * 3 + c) * frame], frame,
                            &p.pixels[((r * 3 + c) * hp.temporal + t) * frame]);
    return p;
}

// Relative L2 error of all rows and of the worst row against the oracle
void print_tower_difference(const std::vector<float>& gpu, const std::vector<float>& ref, int width) {
    double num = 0, den = 0, worst = 0;
    size_t worst_row = 0;
    for (size_t r = 0; r * width < ref.size(); ++r) {
        double rn = 0, rd = 0;
        for (int i = 0; i < width; ++i) {
            const double d = double(gpu[r * width + i]) - ref[r * width + i];
            rn += d * d, rd += double(ref[r * width + i]) * ref[r * width + i];
        }
        num += rn, den += rd;
        if (rd > 0 && std::sqrt(rn / rd) > worst) worst = std::sqrt(rn / rd), worst_row = r;
    }
    std::printf("tower rows vs oracle: %zu rows, relative L2 %.3e, worst row %zu (%.3e)\n", ref.size() / width,
                std::sqrt(num / den), worst_row, worst);
    std::printf("row 0 gpu:");
    for (int i = 0; i < 6; ++i) std::printf(" %.4f", gpu[i]);
    std::printf("\nrow 0 cpu:");
    for (int i = 0; i < 6; ++i) std::printf(" %.4f", ref[i]);
    std::printf("\n");
}

class TimedTower final : public GpuTower {
public:
    TimedTower(std::unique_ptr<GpuTower> in, Stage* s, const ReaderBuild& b)
        : in_(std::move(in)), s_(s), hp_(*b.vision), w_(b.vision_weights) {}
    std::vector<float> encode(const std::vector<TowerImage>& images, const std::atomic<bool>* cancel) override {
        const auto t = Clock::now();
        std::vector<float> rows = in_->encode(images, cancel);
        s_->tower_s += since(t);
        ++s_->tower_calls;
        if (s_->compare_tower && images.size() == 1) {
            const std::vector<float> ref =
                ref::encode_image(oracle_input(images[0], hp_), hp_, *w_, s_->threads, cancel);
            if (ref.size() == rows.size())
                print_tower_difference(rows, ref, hp_.proj_dim);
            else
                std::printf("tower rows vs oracle: sizes differ (gpu %zu, cpu %zu)\n", rows.size(), ref.size());
        }
        return rows;
    }

private:
    std::unique_ptr<GpuTower> in_;
    Stage* s_;
    VisionHparams hp_;
    const VisionWeights* w_;
};

class TimedText final : public GpuText {
public:
    TimedText(std::unique_ptr<GpuText> in, Stage* s) : in_(std::move(in)), s_(s) {}
    int max_seqs() const override { return in_->max_seqs(); }
    size_t n_vocab() const override { return in_->n_vocab(); }
    void reset(int n) override { in_->reset(n); }
    std::vector<const float*> forward(const std::vector<SeqChunk>& chunks) override {
        const auto t = Clock::now();
        auto out = in_->forward(chunks);
        s_->text_s += since(t);
        ++s_->text_calls;
        return out;
    }

private:
    std::unique_ptr<GpuText> in_;
    Stage* s_;
};

std::shared_ptr<GpuOffer> make_offer(Stage* stage) {
    const auto entry = tona::backend::registry::pick_reader("metal");
    if (!entry) return nullptr;
    auto offer = std::make_shared<GpuOffer>();
    offer->available = entry->available ? entry->available() : 0;  // what is free now, as the server offers it
    offer->build = [stage, build = entry->build](const ReaderBuild& b) {
        GpuParts p = build(b);
        if (p.tower) p.tower = std::make_unique<TimedTower>(std::move(p.tower), stage, b);
        if (p.text) p.text = std::make_unique<TimedText>(std::move(p.text), stage);
        return p;
    };
    return offer;
}

struct Files {
    const char* text;
    const char* vision;
    int threads;
};
struct Times {
    double load_s = 0, request_s = 0;
};

GenerateResult run(const Files& f, const GenerateRequest& req, std::shared_ptr<const GpuOffer> offer, Times* t) {
    LoadOptions lo;
    lo.n_threads = f.threads;
    lo.gpu = std::move(offer);
    const auto t0 = Clock::now();
    const auto model = Model::load(f.text, f.vision, lo);
    t->load_s = since(t0);
    const auto t1 = Clock::now();
    GenerateResult r = model->generate(req);
    t->request_s = since(t1);
    return r;
}

// Prints the first places where the texts differ, with a little context
int report_difference(const std::string& a, const std::string& b) {
    size_t shown = 0, i = 0;
    while (i < a.size() && i < b.size() && shown < 5) {
        if (a[i] == b[i]) {
            ++i;
            continue;
        }
        const size_t from = i > 20 ? i - 20 : 0;
        std::printf("differs at byte %zu: cpu \"%s\" gpu \"%s\"\n", i, a.substr(from, 50).c_str(),
                    b.substr(from, 50).c_str());
        ++shown;
        // Skip to the next equal stretch so one change is shown once
        i += 50;
    }
    std::printf("lengths: cpu %zu gpu %zu\n", a.size(), b.size());
    return 1;
}

// A crop of the page first: its tower rows against the oracle, with one token of text. False: no card, or the reader
// fell back to the CPU.
bool probe_tower(const Files& files, const GenerateRequest& req, const std::vector<uint8_t>& rgb) {
    Stage probe;
    probe.compare_tower = true, probe.threads = files.threads;
    const std::shared_ptr<GpuOffer> probe_offer = make_offer(&probe);
    if (!probe_offer) {
        std::fprintf(stderr, "no card\n");
        return false;
    }
    const int cw = std::min(req.image.width, 224), ch = std::min(req.image.height, 224);
    std::vector<uint8_t> crop(static_cast<size_t>(cw) * ch * 3);
    for (int y = 0; y < ch; ++y)
        std::copy_n(&rgb[static_cast<size_t>(y) * req.image.width * 3], static_cast<size_t>(cw) * 3,
                    &crop[static_cast<size_t>(y) * cw * 3]);
    GenerateRequest small_req = req;
    small_req.image = {crop.data(), cw, ch};
    small_req.max_tokens = 1;
    Times t_probe;
    (void)run(files, small_req, probe_offer, &t_probe);
    std::printf("probe: tower calls %d, text calls %d\n", probe.tower_calls, probe.text_calls);
    if (probe.tower_calls == 0 && probe.text_calls == 0) {
        std::fprintf(stderr, "the GPU path was not used for the crop (fell back to the CPU): stopping\n");
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 9) {
        std::fprintf(stderr, "usage: tona-reader-metal text.gguf mmproj.gguf in.rgb w h prompt max_tokens threads\n");
        return 2;
    }
    std::ifstream is(argv[3], std::ios::binary);
    if (!is) {
        std::fprintf(stderr, "cannot read %s\n", argv[3]);
        return 2;
    }
    const std::vector<uint8_t> rgb{std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>()};
    GenerateRequest req;
    req.image = {rgb.data(), static_cast<int>(std::strtol(argv[4], nullptr, 10)),
                 static_cast<int>(std::strtol(argv[5], nullptr, 10))};
    req.prompt = argv[6];
    req.max_tokens = static_cast<int>(std::strtol(argv[7], nullptr, 10));
    req.sampling.no_repeat_ngram_size = 100;
    const Files files{argv[1], argv[2], static_cast<int>(std::strtol(argv[8], nullptr, 10))};
    tona::metal::register_backend();
    try {
        Times t_cpu, t_gpu;
        if (!probe_tower(files, req, rgb)) return 2;
        const GenerateResult cpu = run(files, req, nullptr, &t_cpu);
        std::printf("cpu: load %.2f s, request %.2f s, prompt %d tokens (image %d), %d new\n", t_cpu.load_s,
                    t_cpu.request_s, cpu.prompt_tokens, cpu.image_tokens, cpu.new_tokens);
        Stage stage;
        const std::shared_ptr<GpuOffer> offer = make_offer(&stage);
        if (!offer) {
            std::fprintf(stderr, "no card\n");
            return 2;
        }
        const GenerateResult gpu = run(files, req, offer, &t_gpu);
        std::printf("gpu: load %.2f s, request %.2f s, prompt %d tokens (image %d), %d new\n", t_gpu.load_s,
                    t_gpu.request_s, gpu.prompt_tokens, gpu.image_tokens, gpu.new_tokens);
        std::printf("gpu stages: tower %.3f s in %d calls, text %.3f s in %d calls\n", stage.tower_s, stage.tower_calls,
                    stage.text_s, stage.text_calls);
        if (stage.tower_calls == 0 && stage.text_calls == 0) {
            std::printf("the card path was not used (fell back to the CPU)\n");
            return 1;
        }
        std::printf("--- cpu text ---\n%s\n--- gpu text ---\n%s\n", cpu.text.c_str(), gpu.text.c_str());
        if (cpu.text == gpu.text) {
            std::printf("texts equal\n");
            return 0;
        }
        return report_difference(cpu.text, gpu.text);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
