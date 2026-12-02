// Inkling depth attention and loop controller (kernels/ik_mix.h) against the CPU reference at the model's shapes
// (d = 2304, up to 9 block states, 1 and 3 queries, rank 64). The controller runs against the real ref::controller on
// synthetic F32 tensors; the tensors of the model follow with the oracle traces. A token alone and in a call of 4 must
// agree bit for bit.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/ik_mix.h"
#include "models/inkling/ref/ref_inkling_ops.h"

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
    std::vector<float> res((size_t)n_tok * nq * kD);  // [token][query][d]; a call writes [query][token of the call][d]
    for (int t = 0; t < n_tok; t += width) {
        const int n = std::min(width, n_tok - t);
        IkMixArgs a{};
        a.states = dst.as<float>() + (size_t)t * n_states * kD, a.queries = dq.as<float>();
        a.out = out.as<float>(), a.d = kD, a.n_states = n_states, a.n_queries = nq;
        a.n_tok = n, a.eps = 1e-6f;
        launch_ik_depth_mix(a, nullptr);
        cuda_check(cudaDeviceSynchronize(), "sync");
        const std::vector<float> call = download(out, (size_t)n * nq * kD);
        for (int q = 0; q < nq; ++q)
            for (int i = 0; i < n; ++i)
                std::copy_n(call.begin() + ((size_t)q * n + i) * kD, kD, res.begin() + ((size_t)(t + i) * nq + q) * kD);
    }
    return res;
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
    int fails = worst_abs(g1, ref) > 5e-6 ? 1 : 0;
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

// The real ref::controller on F32 tensors built from the same weights
std::vector<float> ctl_cpu(const CtlWeights& w, const std::vector<float>& cur, const std::vector<float>& msg,
                           int n_tok) {
    auto tensor = [](const std::vector<float>& v, uint64_t in, uint64_t out) {
        tona::TensorInfo t;
        t.dims = {in, out};
        t.type = 0;  // F32
        t.bytes = v.size() * 4;
        t.data = reinterpret_cast<const uint8_t*>(v.data());
        return t;
    };
    const tona::TensorInfo down = tensor(w.down, 2 * kD, kRank), gain = tensor(w.gain, kRank, kD),
                           forget = tensor(w.forget, kRank, kD);
    std::vector<float> out;
    for (int t = 0; t < n_tok; ++t) {
        const std::vector<float> c(cur.begin() + (size_t)t * kD, cur.begin() + (size_t)(t + 1) * kD),
            m(msg.begin() + (size_t)t * kD, msg.begin() + (size_t)(t + 1) * kD);
        const auto o = tona::ref::controller({&down, &gain, &forget}, c, m);
        out.insert(out.end(), o.begin(), o.end());
    }
    return out;
}

std::vector<float> ctl_gpu(const CtlWeights& w, const std::vector<float>& cur, const std::vector<float>& msg, int n_tok,
                           int width) {
    DevBuf dc = upload(cur), dm = upload(msg), dd = upload(w.down), dg = upload(w.gain), df = upload(w.forget);
    DevBuf sgate((size_t)n_tok * kRank * 4), out((size_t)n_tok * kD * 4);
    DevBuf xn((size_t)n_tok * 2 * kD * 4);
    for (int t = 0; t < n_tok; t += width) {
        const int n = std::min(width, n_tok - t);
        IkCtlArgs a{dc.as<float>() + (size_t)t * kD,
                    dm.as<float>() + (size_t)t * kD,
                    dd.as<float>(),
                    dg.as<float>(),
                    df.as<float>(),
                    sgate.as<float>(),
                    out.as<float>() + (size_t)t * kD,
                    kD,
                    kRank,
                    n};
        if (width > 8) a.xn = xn.as<float>();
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
    int fails = worst_abs(g1, ref) > 5e-6 ? 1 : 0;
    if (n_tok <= 8 && std::memcmp(ctl_gpu(w, cur, msg, n_tok, n_tok).data(), g1.data(), g1.size() * 4) != 0) {
        std::printf("  call of %d differs from calls of 1\n", n_tok);
        ++fails;
    }
    if (n_tok > 8) {  // the wide path (float GEMMs) against the reference
        // 1e-4: the GEMM splits the F32 weights into two BF16 parts (16 mantissa bits, relative error 2^-17 each),
        // which puts up to 2e-5 abs error on a gate of up to 8 (measured over 200 tokens: 1.7e-5 to 2.0e-5). The 64
        // gates reach an output through gain weights of up to 0.3 and a message of up to 2 (tanh' <= 1): at most
        // sqrt(64) * 0.3 * 2 * 2e-5 = 1e-4 in the rms sense; measured 4.3e-5 (37 tokens), 5.3e-5 (200 tokens)
        const double wide = worst_abs(ctl_gpu(w, cur, msg, n_tok, n_tok), ref);
        fails += wide > 1e-4;
        std::printf("controller, %d tokens, wide path: worst abs error %.2e, %s\n", n_tok, wide,
                    wide > 1e-4 ? "FAILED" : "ok");
    }
    std::printf("controller, %d tokens: worst abs error %.2e, %s\n", n_tok, worst_abs(g1, ref),
                fails ? "FAILED" : "ok");
    return fails;
}

}  // namespace

int main() {
    int fails = check_mix(2, 1, 2) + check_mix(7, 1, 4) + check_mix(7, 3, 4) + check_mix(9, 3, 1);
    fails += check_controller(1) + check_controller(4) + check_controller(37) + check_controller(200);
    std::printf(fails ? "test_cuda_ik_mix: %d FAILED\n" : "test_cuda_ik_mix: ok\n", fails);
    return fails ? 1 : 0;
}
