// Inkling depth attention and loop controller (kernels/ik_mix.h) against the CPU reference at the model's shapes
// (d = 2304, up to 7 block states, 1 and 3 queries, rank 64). The CPU controller needs model tensors, so the test
// repeats its formula (ref::controller) on plain vectors with the same rms_norm and double dot products; the real
// tensors are checked against the oracle traces later. A token alone and in a call of 4 must agree bit for bit.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backend/cuda/device.h"
#include "backend/cuda/kernels/ik_mix.h"
#include "cpu/ref_inkling_ops.h"

namespace {

using namespace tona::cuda;
std::mt19937 rng(11);
constexpr int kD = 2304, kRank = 64;

std::vector<float> random_vec(size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

template <class T>
DevBuf upload(const std::vector<T>& v) {
    DevBuf b(std::max<size_t>(v.size() * sizeof(T), 4));
    cuda_check(cudaMemcpy(b.raw(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return b;
}

std::vector<float> download(const DevBuf& b, size_t n) {
    std::vector<float> v(n);
    cuda_check(cudaMemcpy(v.data(), b.raw(), n * 4, cudaMemcpyDeviceToHost), "download");
    return v;
}

double worst_abs(const std::vector<float>& a, const std::vector<float>& b) {
    double w = 0;
    for (size_t i = 0; i < a.size(); ++i) w = std::max(w, (double)std::fabs(a[i] - b[i]));
    return w;
}

// n_tok tokens, each with n_states states (the last is the current input), through the GPU in calls of `width`
std::vector<float> mix_gpu(const std::vector<float>& st, const std::vector<float>& qs, int n_states, int nq, int n_tok,
                           int width) {
    DevBuf dst = upload(st), dq = upload(qs), out((size_t)n_tok * nq * kD * 4);
    for (int t = 0; t < n_tok; t += width) {
        const int n = std::min(width, n_tok - t);
        IkMixArgs a{dst.as<float>() + (size_t)t * n_states * kD,
                    dq.as<float>(),
                    out.as<float>() + (size_t)t * nq * kD,
                    kD,
                    n_states,
                    nq,
                    n,
                    1e-6f};
        launch_ik_depth_mix(a, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "sync");
    return download(out, (size_t)n_tok * nq * kD);
}

int check_mix(int n_states, int nq, int n_tok) {
    const auto st = random_vec((size_t)n_tok * n_states * kD, -3, 3), qs = random_vec((size_t)nq * kD, -1, 1);
    std::vector<float> ref;
    for (int t = 0; t < n_tok; ++t) {
        std::vector<std::vector<float>> blocks;  // oldest first; the GPU buffer holds the newest first
        for (int s = n_states - 2; s >= 0; --s) {
            const float* p = &st[((size_t)t * n_states + s) * kD];
            blocks.emplace_back(p, p + kD);
        }
        const float* c = &st[((size_t)t * n_states + n_states - 1) * kD];
        for (const auto& o : tona::ref::depth_mix(blocks, std::vector<float>(c, c + kD), qs, nq))
            ref.insert(ref.end(), o.begin(), o.end());
    }
    const auto g1 = mix_gpu(st, qs, n_states, nq, n_tok, 1);
    int fails = worst_abs(g1, ref) > 2e-6 ? 1 : 0;
    for (int width : {2, n_tok})
        if (std::memcmp(mix_gpu(st, qs, n_states, nq, n_tok, width).data(), g1.data(), g1.size() * 4) != 0) {
            std::printf("  width %d differs from width 1\n", width);
            ++fails;
        }
    std::printf("depth mix, %d states, %d queries, %d tokens: worst abs error %.2e, %s\n", n_states, nq, n_tok,
                worst_abs(g1, ref), fails ? "FAILED" : "ok");
    return fails;
}

struct CtlWeights {
    std::vector<float> down, gain, forget;
};

std::vector<float> ctl_cpu(const CtlWeights& w, const std::vector<float>& cur, const std::vector<float>& msg,
                           int n_tok) {
    std::vector<float> out;
    for (int t = 0; t < n_tok; ++t) {
        std::vector<float> in(2 * kD), c(cur.begin() + (size_t)t * kD, cur.begin() + (size_t)(t + 1) * kD);
        std::copy(c.begin(), c.end(), in.begin());
        std::copy(msg.begin() + (size_t)t * kD, msg.begin() + (size_t)(t + 1) * kD, in.begin() + kD);
        tona::ref::rms_norm(in.data(), kD, 1e-6f);
        tona::ref::rms_norm(in.data() + kD, kD, 1e-6f);
        auto dot = [](const float* a, const float* b, int n) {
            double s = 0;
            for (int i = 0; i < n; ++i) s += (double)a[i] * b[i];
            return (float)s;
        };
        std::vector<float> gate(kRank);
        for (int j = 0; j < kRank; ++j) gate[j] = dot(&w.down[(size_t)j * 2 * kD], in.data(), 2 * kD);
        for (int i = 0; i < kD; ++i) {
            const float gn = dot(&w.gain[(size_t)i * kRank], gate.data(), kRank);
            const float fg = dot(&w.forget[(size_t)i * kRank], gate.data(), kRank);
            const float m = msg[(size_t)t * kD + i];
            out.push_back((c[i] - std::tanh(fg) * c[i]) + std::tanh(gn) * m);
        }
    }
    return out;
}

std::vector<float> ctl_gpu(const CtlWeights& w, const std::vector<float>& cur, const std::vector<float>& msg, int n_tok,
                           int width) {
    DevBuf dc = upload(cur), dm = upload(msg), dd = upload(w.down), dg = upload(w.gain), df = upload(w.forget);
    DevBuf sin_((size_t)n_tok * 2 * kD * 4), sgate((size_t)n_tok * kRank * 4), out((size_t)n_tok * kD * 4);
    for (int t = 0; t < n_tok; t += width) {
        const int n = std::min(width, n_tok - t);
        IkCtlArgs a{dc.as<float>() + (size_t)t * kD,
                    dm.as<float>() + (size_t)t * kD,
                    dd.as<float>(),
                    dg.as<float>(),
                    df.as<float>(),
                    sin_.as<float>(),
                    sgate.as<float>(),
                    out.as<float>() + (size_t)t * kD,
                    kD,
                    kRank,
                    n};
        launch_ik_controller(a, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "sync");
    return download(out, (size_t)n_tok * kD);
}

int check_controller(int n_tok) {
    const CtlWeights w{random_vec((size_t)kRank * 2 * kD, -0.05f, 0.05f), random_vec((size_t)kD * kRank, -0.3f, 0.3f),
                       random_vec((size_t)kD * kRank, -0.3f, 0.3f)};
    const auto cur = random_vec((size_t)n_tok * kD, -2, 2), msg = random_vec((size_t)n_tok * kD, -2, 2);
    const auto ref = ctl_cpu(w, cur, msg, n_tok), g1 = ctl_gpu(w, cur, msg, n_tok, 1);
    int fails = worst_abs(g1, ref) > 2e-6 ? 1 : 0;
    if (std::memcmp(ctl_gpu(w, cur, msg, n_tok, n_tok).data(), g1.data(), g1.size() * 4) != 0) {
        std::printf("  call of %d differs from calls of 1\n", n_tok);
        ++fails;
    }
    std::printf("controller, %d tokens: worst abs error %.2e, %s\n", n_tok, worst_abs(g1, ref),
                fails ? "FAILED" : "ok");
    return fails;
}

}  // namespace

int main() {
    int fails = check_mix(2, 1, 2) + check_mix(7, 1, 4) + check_mix(7, 3, 4) + check_mix(9, 3, 1);
    fails += check_controller(1) + check_controller(4);
    std::printf(fails ? "test_cuda_ik_mix: %d FAILED\n" : "test_cuda_ik_mix: ok\n", fails);
    return fails ? 1 : 0;
}
