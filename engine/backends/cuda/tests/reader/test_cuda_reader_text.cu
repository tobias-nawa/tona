// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The CUDA language model of the MinerU reader against the FP32 oracle, teacher forced: two sequences share every pass
// (a prompt of several rows, then one row each per step, the same tokens as the oracle gets). Per step the largest
// difference among the oracle's top 8 logits and the top-1 agreement. Synthetic pair by default; with two arguments
// (text GGUF, projector GGUF) also the real model. Needs the GPU.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <vector>

#include "backends/cuda/models/mineru/text.h"
#include "models/mineru/fast_ops.h"
#include "models/mineru/gpu_reader.h"
#include "models/mineru/oracle_lm.h"
#include "models/mineru/tests/mini_mineru_fixture.h"

namespace fs = std::filesystem;
using namespace tona;
using namespace tona::mineru;

namespace {

int g_failed = 0;
#define EXPECT(c)                                                     \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c); \
            ++g_failed;                                               \
        }                                                             \
    } while (0)

struct Files {
    std::string text, vision;
};

// Row i of a sequence: a token embedding, position (i, i, i)
std::vector<float> rows_of(const ref::LmOracle& lm, const std::vector<int>& tokens, int n_embd) {
    std::vector<float> e(tokens.size() * static_cast<size_t>(n_embd));
    for (size_t i = 0; i < tokens.size(); ++i) lm.embed(tokens[i], e.data() + i * static_cast<size_t>(n_embd));
    return e;
}

struct Worst {
    double diff = 0;
    int top1_misses = 0;
};

void compare(const float* got, const std::vector<float>& want, Worst& w) {
    std::vector<int> order(want.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 8, order.end(), [&](int a, int b) { return want[a] > want[b]; });
    for (int k = 0; k < 8; ++k) w.diff = std::max(w.diff, double(std::fabs(got[order[k]] - want[order[k]])));
    const int top = static_cast<int>(std::max_element(got, got + want.size()) - got);
    if (top != order[0]) ++w.top1_misses;
}

void run(const Files& f, const char* label, double bound) {
    const Gguf gt(f.text), gv(f.vision);
    const TextHparams th = read_text_hparams(gt);
    const VisionHparams vh = read_vision_hparams(gv);
    const TextWeights tw = bind_text(gt, th);
    const VisionWeights vw = bind_vision(gv, vh);
    ReaderBuild build;
    build.text = &th, build.text_weights = &tw, build.vision = &vh, build.vision_weights = &vw;
    build.limits = reader_limits(th, vh);
    build.placement = GpuPlacement::Resident;
    {  // the model in a range of exactly the size the plan gives it (build_reader carves that much from lent memory)
        const size_t bytes = static_cast<size_t>(tona::cuda::reader::text_bytes(build));
        void* range = nullptr;
        EXPECT(cudaMalloc(&range, bytes) == cudaSuccess);
        tona::mineru::GpuArena lent;
        lent.base = range, lent.bytes = bytes;
        try {
            (void)tona::cuda::reader::make_text(build, lent);
        } catch (const std::exception& e) {
            std::printf("FAILED: the text model does not fit the memory of its plan: %s\n", e.what());
            ++g_failed;
        }
        (void)cudaFree(range);
    }
    const auto gpu = tona::cuda::reader::make_text(build, {});
    gpu->reset(2);
    ref::LmOracle lm0(th, tw, 4), lm1(th, tw, 4), cpu0(th, tw, 4, fast::kernels());
    const std::vector<int> prompt0 = {5, 17, 99, 3, 42, 7, 8, 60, 21, 33, 9, 1, 2, 77, 12, 31, 90, 14, 6, 25},
                           prompt1 = {11, 4, 70, 33, 8, 19, 52};
    const int n_embd = th.n_embd;
    const std::vector<float> e0 = rows_of(lm0, prompt0, n_embd), e1 = rows_of(lm1, prompt1, n_embd);
    auto pos = [](int from, int n) {
        std::vector<Pos3> p(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) p[static_cast<size_t>(i)] = {from + i, from + i / 2, from + i};
        return p;
    };
    const std::vector<Pos3> p0 = pos(0, 20), p1 = pos(0, 7);
    Worst worst, cpu_worst;
    const std::vector<float> w0 = lm0.forward(e0.data(), 20, p0.data()), w1 = lm1.forward(e1.data(), 7, p1.data());
    auto out = gpu->forward({{0, 20, e0.data(), p0.data()}, {1, 7, e1.data(), p1.data()}});
    compare(out[0], w0, worst);
    compare(out[1], w1, worst);
    compare(cpu0.forward(e0.data(), 20, p0.data()).data(), w0, cpu_worst);
    int at0 = 20, at1 = 7;
    for (int step = 0; step < 16; ++step) {
        const std::vector<int> t0 = {(step * 37 + 3) % 200}, t1 = {(step * 53 + 11) % 200};
        const std::vector<float> a = rows_of(lm0, t0, n_embd), b = rows_of(lm1, t1, n_embd);
        const std::vector<Pos3> q0 = pos(at0, 1), q1 = pos(at1, 1);
        const std::vector<float> x0 = lm0.forward(a.data(), 1, q0.data()), x1 = lm1.forward(b.data(), 1, q1.data());
        out = gpu->forward({{0, 1, a.data(), q0.data()}, {1, 1, b.data(), q1.data()}});
        compare(out[0], x0, worst);
        compare(out[1], x1, worst);
        compare(cpu0.forward(a.data(), 1, q0.data()).data(), x0, cpu_worst);
        ++at0, ++at1;
    }
    std::printf("%s: 2 sequences, 1 prompt pass and 16 steps: worst top-8 logit difference %.3f, top-1 misses %d\n",
                label, worst.diff, worst.top1_misses);
    std::printf("  for reference, the CPU reader's own kernels against the oracle: worst %.3f, top-1 misses %d\n",
                cpu_worst.diff, cpu_worst.top1_misses);
    // Random tokens leave near ties between the best logits, and the CPU reader's own kernels (activations in 8 bits)
    // miss them too: the card must stay within the same scale as the CPU reader, and miss no more often than it.
    EXPECT(worst.diff <= std::max(bound, 1.5 * cpu_worst.diff));
    EXPECT(worst.top1_misses <= cpu_worst.top1_misses);
}

// A head size without a kernel is an error of the build (the reader then stays on the CPU), never a silent skip
void expect_no_kernel_error(const Files& f) {
    const Gguf gt(f.text), gv(f.vision);
    const TextHparams th = read_text_hparams(gt);
    const VisionHparams vh = read_vision_hparams(gv);
    const TextWeights tw = bind_text(gt, th);
    const VisionWeights vw = bind_vision(gv, vh);
    ReaderBuild build;
    build.text = &th, build.text_weights = &tw, build.vision = &vh, build.vision_weights = &vw;
    build.limits = reader_limits(th, vh);
    build.placement = GpuPlacement::Resident;
    bool threw = false;
    try {
        (void)tona::cuda::reader::make_text(build, {});
    } catch (const GpuFailed&) {
        threw = true;
    }
    EXPECT(threw && th.head_dim == 16);
}

}  // namespace

int main(int argc, char** argv) {
    const fs::path dir = fs::temp_directory_path() / "tona_cuda_mineru_text";
    fs::create_directories(dir);
    try {
        const Files mini{(dir / "t.gguf").string(), (dir / "v.gguf").string()};
        test::MiniOptions wide;
        wide.head_dim = 64;  // the sizes the attention kernel has (64 and 128); the default fixture has 16
        test::write_text(mini.text, wide);
        test::write_vision(mini.vision, {});
        run(mini, "synthetic", 0.35);
        const Files narrow{(dir / "t16.gguf").string(), (dir / "v.gguf").string()};
        test::write_text(narrow.text, {});
        expect_no_kernel_error(narrow);
        if (argc > 2) run({argv[1], argv[2]}, "real", 0.35);
    } catch (const std::exception& e) {
        std::printf("FAILED: %s\n", e.what());
        ++g_failed;
    }
    fs::remove_all(dir);
    std::printf(g_failed ? "test_cuda_reader_text: FAILED\n" : "test_cuda_reader_text: ok\n");
    return g_failed ? 1 : 0;
}
