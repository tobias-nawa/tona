// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The HIP tower of the MinerU reader against the FP32 oracle: image rows of one call with several images (the attention
// of an image must not see another), resident and streamed, and a cancel. On the synthetic pair by default; with two
// arguments (text GGUF, projector GGUF) also on the real model with a page-like image. Needs the GPU.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "backends/hip/models/mineru/tower.h"
#include "gguf/quant.h"
#include "models/mineru/fast_ops.h"
#include "models/mineru/gpu_reader.h"
#include "models/mineru/oracle_ops.h"
#include "models/mineru/oracle_vision.h"
#include "models/mineru/tests/mini_mineru_fixture.h"
#include "models/mineru/tests/test_images.h"

namespace fs = std::filesystem;

static int g_failed = 0;
#define EXPECT(c)                                                     \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c); \
            ++g_failed;                                               \
        }                                                             \
    } while (0)
using namespace tona;
using namespace tona::mineru;

namespace {

struct Files {
    std::string text, vision;
};

struct Case {
    int w, h;
};

// Relative L2 error and the largest absolute error of a against b
struct Diff {
    double rel = 0, max_abs = 0;
};

Diff compare(const std::vector<float>& a, const std::vector<float>& b) {
    Diff d;
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = double(a[i]) - double(b[i]);
        num += e * e;
        den += double(b[i]) * double(b[i]);
        d.max_abs = std::fmax(d.max_abs, std::fabs(e));
    }
    d.rel = std::sqrt(num / std::fmax(den, 1e-30));
    return d;
}

// The patch embedding on the host, once with plain loops over the merge-ordered patches and once with the oracle's own
// functions (frame of every temporal kernel through ref::linear, summed); the stage must agree
std::vector<float> host_patch_embed(const PreparedImage& img, const VisionHparams& vh, const VisionWeights& vw) {
    const int E = vh.n_embd, cols = 3 * vh.patch * vh.patch, n = img.grid_h * img.grid_w, pp = vh.patch * vh.patch;
    const size_t row = size_t(3) * vh.temporal * pp;
    std::vector<float> x(static_cast<size_t>(n) * E, 0.0f), w(static_cast<size_t>(cols)), xo(x.size()), part(x.size()),
        frame(static_cast<size_t>(n) * cols);
    for (int t = 0; t < vh.temporal; ++t) {
        const TensorInfo& kernel = *vw.patch_embd[static_cast<size_t>(t)];
        for (int p = 0; p < n; ++p) {
            for (int c = 0; c < 3; ++c) {
                const float* src = img.pixels.data() + size_t(p) * row + size_t(c * vh.temporal + t) * pp;
                std::copy_n(src, pp, frame.data() + size_t(p) * cols + size_t(c) * pp);
            }
        }
        for (int e = 0; e < E; ++e) {
            dequantize_rows(kernel.type, kernel.data, e, 1, cols, w.data());
            for (int p = 0; p < n; ++p) {
                double a = 0;
                for (int c = 0; c < cols; ++c) a += double(frame[size_t(p) * cols + c]) * w[static_cast<size_t>(c)];
                x[size_t(p) * E + e] += float(a);
            }
        }
        ref::linear(frame.data(), n, kernel, nullptr, t == 0 ? xo.data() : part.data(), 1);
        if (t > 0) {
            for (size_t i = 0; i < xo.size(); ++i) xo[i] += part[i];
        }
    }
    EXPECT(compare(x, xo).rel < 1e-5);
    return x;
}

// One matrix of the merger on the host (plain loops), checked against ref::linear
struct MatShape {
    int rows, out, in;
    bool gelu;
};

std::vector<float> host_matrix(const TensorInfo& t, const TensorInfo* bias, const std::vector<float>& in,
                               const MatShape& sh) {
    const int rows = sh.rows, rr = sh.out, kk = sh.in;
    std::vector<float> out(static_cast<size_t>(rows) * rr), ow(out.size()), wrow(static_cast<size_t>(kk)),
        b = ref::f32_vector(*bias);
    ref::linear(in.data(), rows, t, bias, ow.data(), 1);
    for (int r = 0; r < rr; ++r) {
        ref::expand_row(t, r, wrow.data());
        for (int i = 0; i < rows; ++i) {
            double a = b[static_cast<size_t>(r)];
            for (int c = 0; c < kk; ++c) a += double(in[size_t(i) * kk + c]) * wrow[static_cast<size_t>(c)];
            out[size_t(i) * rr + r] = static_cast<float>(a);
        }
    }
    EXPECT(compare(out, ow).rel < 1e-5);
    if (sh.gelu) {
        for (float& v : out) v = static_cast<float>(0.5 * v * (1 + std::erf(v * 0.7071067811865476)));
    }
    return out;
}

// Zero layers on the host, stage by stage: patch embedding, post norm, the two matrices of the merger
std::vector<float> emulate_no_layers(const PreparedImage& img, const VisionHparams& vh, const VisionWeights& vw) {
    const int E = vh.n_embd, n = img.grid_h * img.grid_w, wide = 4 * E, rows = n / 4;
    const std::vector<float> x = host_patch_embed(img, vh, vw);
    std::vector<float> normed(x.size());
    ref::layer_norm(x.data(), n, E, {vw.post_ln_w, vw.post_ln_b, vh.ln_eps, 1}, normed.data());
    const std::vector<float> hid = host_matrix(*vw.mm0_w, vw.mm0_b, normed, {rows, wide, wide, true});
    return host_matrix(*vw.mm2_w, vw.mm2_b, hid, {rows, vh.proj_dim, wide, false});
}

void print_row_errors(const std::vector<float>& got, const std::vector<float>& want, size_t width) {
    std::printf("  relative error per row:");
    for (size_t r = 0; r < std::min<size_t>(12, got.size() / width); ++r) {
        const std::vector<float> a(got.begin() + r * width, got.begin() + (r + 1) * width),
            b(want.begin() + r * width, want.begin() + (r + 1) * width);
        std::printf(" %.1e", compare(a, b).rel);
    }
    std::printf("\n");
}

struct PlacementCheck {
    const std::vector<PreparedImage>& prepared;
    const VisionHparams& vh;
    const VisionWeights& vw;
    double bound;
    const char* label;
    size_t keep_layers;
};

void check_placement(const ReaderBuild& build, const PlacementCheck& c) {
    const auto tower = tona::gpu::mineru::make_tower(build, {});
    std::vector<TowerImage> in;
    in.reserve(c.prepared.size());
    for (const PreparedImage& p : c.prepared) in.push_back({p.grid_h, p.grid_w, first_frame_patches(p, c.vh)});
    const std::vector<float> got = tower->encode(in, nullptr);
    std::vector<float> want;
    for (const PreparedImage& p : c.prepared) {
        const std::vector<float> one = ref::encode_image(p, c.vh, c.vw, 8, nullptr, fast::kernels());
        want.insert(want.end(), one.begin(), one.end());
    }
    EXPECT(got.size() == want.size());
    const Diff d = compare(got, want);
    if (c.keep_layers == 0) {
        const std::vector<float> emu = emulate_no_layers(c.prepared[0], c.vh, c.vw);
        std::printf("  zero layers: gpu vs host %.2e, oracle vs host %.2e\n", compare(got, emu).rel,
                    compare(want, emu).rel);
        EXPECT(compare(got, emu).rel < 5e-3);
    }
    std::printf("%s %s: %zu images, %zu rows, relative L2 error %.2e, largest %.2e\n", c.label,
                build.placement == GpuPlacement::Resident ? "resident" : "streamed", c.prepared.size(),
                got.size() / static_cast<size_t>(c.vh.proj_dim), d.rel, d.max_abs);
    if (d.rel > c.bound) print_row_errors(got, want, static_cast<size_t>(c.vh.proj_dim));
    EXPECT(d.rel <= c.bound);
    const std::atomic<bool> stop{true};
    if (c.keep_layers > 0) EXPECT(tower->encode(in, &stop).empty());  // the stop is looked at between layers
}

void run(const Files& f, const std::vector<Case>& cases, double bound, const char* label, size_t keep_layers = 1000) {
    const Gguf gt(f.text), gv(f.vision);
    const TextHparams th = read_text_hparams(gt);
    const VisionHparams vh = read_vision_hparams(gv);
    const TextWeights tw = bind_text(gt, th);
    VisionWeights vw = bind_vision(gv, vh);
    if (vw.layers.size() > keep_layers) vw.layers.resize(keep_layers);
    std::vector<PreparedImage> prepared;
    std::vector<std::vector<uint8_t>> pixels;
    for (const Case& c : cases) {
        pixels.push_back(test::page_like(c.w, c.h));
        prepared.push_back(prepare_image({pixels.back().data(), c.w, c.h}, vh));
    }
    ReaderBuild build;
    build.text = &th, build.text_weights = &tw, build.vision = &vh, build.vision_weights = &vw;
    build.limits = reader_limits(th, vh);
    const PlacementCheck check{prepared, vh, vw, bound, label, keep_layers};
    for (const GpuPlacement place : {GpuPlacement::Resident, GpuPlacement::Streamed}) {
        build.placement = place;
        check_placement(build, check);
    }
}

// How long a chat waits for the tower: the time from raising the yield flag to the return of encode(), for the largest
// image the page reader makes (a layout call), and the time of the whole call. Printed, not bounded: it depends on the
// card.
void time_the_stop(const Files& f) {
    const Gguf gt(f.text), gv(f.vision);
    const TextHparams th = read_text_hparams(gt);
    const VisionHparams vh = read_vision_hparams(gv);
    const TextWeights tw = bind_text(gt, th);
    const VisionWeights vw = bind_vision(gv, vh);
    const std::vector<uint8_t> px = test::page_like(1036, 1036);
    const PreparedImage img = prepare_image({px.data(), 1036, 1036}, vh);
    ReaderBuild build;
    build.text = &th, build.text_weights = &tw, build.vision = &vh, build.vision_weights = &vw;
    build.limits = reader_limits(th, vh);
    build.placement = GpuPlacement::Streamed;
    const auto tower = tona::gpu::mineru::make_tower(build, {});
    const std::vector<TowerImage> in = {{img.grid_h, img.grid_w, first_frame_patches(img, vh)}};
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    tower->encode(in, nullptr);  // warm start
    const auto t0 = Clock::now();
    tower->encode(in, nullptr);
    const double whole = ms(t0, Clock::now());
    std::atomic<bool> yield{false};
    tower->set_yield(&yield);
    double worst = 0;
    for (int i = 0; i < 5; ++i) {
        yield = false;
        Clock::time_point raised;
        std::thread t([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(60 + 20 * i));
            raised = Clock::now();
            yield = true;
        });
        const bool stopped = tower->encode(in, nullptr).empty();
        const auto back = Clock::now();
        t.join();
        EXPECT(stopped);
        worst = std::max(worst, ms(raised, back));
    }
    std::printf("tower call of %d patches: %.0f ms whole, %.1f ms from the yield flag to the return (worst of 5)\n",
                img.grid_h * img.grid_w, whole, worst);
}

}  // namespace

int main(int argc, char** argv) {
    const fs::path dir = fs::temp_directory_path() / "tona_hip_mineru_tower";
    fs::create_directories(dir);
    try {
        const Files mini{(dir / "t.gguf").string(), (dir / "v.gguf").string()};
        test::write_text(mini.text, {});
        test::write_vision(mini.vision, {});
        for (size_t k : {size_t(0), size_t(1)}) run(mini, {{84, 84}}, 5e-3, "synthetic-layers", k);
        run(mini, {{280, 196}, {84, 84}, {196, 140}}, 5e-3, "synthetic");
        // sixteen small images in one batch: each is its own group of queries in the attention block list
        run(mini, std::vector<Case>(16, Case{56, 56}), 5e-3, "synthetic-small-images");
        // Real model, two crops. Measured 2.8e-3 (1 image, 32 layers: 7.6e-4 after 30 layers, 1.3e-3 after 31); the
        // last two layers carry the large activations of the tower (largest absolute error 20 on values of that size),
        // where the F16 inputs of the products show. The page text is the proof that decides (reader parity test).
        if (argc > 2) run({argv[1], argv[2]}, {{224, 168}, {168, 126}}, 5e-3, "real");
        if (argc > 2) time_the_stop({argv[1], argv[2]});
    } catch (const std::exception& e) {
        std::printf("FAILED: %s\n", e.what());
        ++g_failed;
    }
    fs::remove_all(dir);
    std::printf(g_failed ? "test_gpu_mineru_tower: FAILED\n" : "test_gpu_mineru_tower: ok\n");
    return g_failed ? 1 : 0;
}
