// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One page through the page reader twice, on the CPU path and on the card, with the time of each stage on the card:
//   tona-reader-cuda <text.gguf> <mmproj.gguf> <in.rgb> <w> <h> <prompt> <max_tokens> <threads>
// Exit 0 when both texts are equal, 1 when they differ (the first differing places are printed), 2 on a usage error.
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "backends/cuda/cuda.h"
#include "models/mineru/gpu_reader.h"
#include "models/mineru/mineru_model.h"

namespace {

using Clock = std::chrono::steady_clock;
using namespace tona::mineru;

struct Stage {
    double tower_s = 0, text_s = 0;
    int tower_calls = 0, text_calls = 0;
};

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

class TimedTower final : public GpuTower {
public:
    TimedTower(std::unique_ptr<GpuTower> in, Stage* s) : in_(std::move(in)), s_(s) {}
    std::vector<float> encode(const std::vector<TowerImage>& images, const std::atomic<bool>* cancel) override {
        const auto t = Clock::now();
        std::vector<float> rows = in_->encode(images, cancel);
        s_->tower_s += since(t);
        ++s_->tower_calls;
        return rows;
    }

private:
    std::unique_ptr<GpuTower> in_;
    Stage* s_;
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
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return nullptr;
    auto offer = std::make_shared<GpuOffer>();
    // Half of what is free: the reader is the only user of this card in the run, and the rest stays as reserve
    offer->available = static_cast<int64_t>(free_b / 2);
    offer->build = [stage](const ReaderBuild& b) {
        GpuParts p = tona::cuda::build_reader(b);
        if (p.tower) p.tower = std::make_unique<TimedTower>(std::move(p.tower), stage);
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

}  // namespace

int main(int argc, char** argv) {
    if (argc != 9) {
        std::fprintf(stderr, "usage: tona-reader-cuda text.gguf mmproj.gguf in.rgb w h prompt max_tokens threads\n");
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
    try {
        Times t_cpu, t_gpu;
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
