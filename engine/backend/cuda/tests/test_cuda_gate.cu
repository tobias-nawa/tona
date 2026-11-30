// The learned-gate kernels (kernels/gate_lowrank.h) against a host reference: logits += B * (A * x) for 1 to 8 tokens.
// Needs the GPU, no model file.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "backend/cuda/device.h"
#include "backend/cuda/kernels/gate_lowrank.h"

namespace {

using namespace tona::cuda;

int check(int nb, int d, int rank, int n_expert) {
    std::mt19937 rng(static_cast<unsigned>(nb * 131 + d));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<__half> a(static_cast<size_t>(rank) * d), b(static_cast<size_t>(n_expert) * rank);
    std::vector<float> x(static_cast<size_t>(nb) * d), logits(static_cast<size_t>(nb) * n_expert);
    for (auto& v : a) v = __float2half(nd(rng) * 0.1f);
    for (auto& v : b) v = __float2half(nd(rng) * 0.1f);
    for (auto& v : x) v = nd(rng);
    for (auto& v : logits) v = nd(rng);
    std::vector<float> want = logits;
    for (int t = 0; t < nb; ++t) {
        std::vector<double> p(rank, 0.0);
        for (int j = 0; j < rank; ++j)
            for (int k = 0; k < d; ++k) p[j] += static_cast<double>(__half2float(a[j * d + k])) * x[t * d + k];
        for (int e = 0; e < n_expert; ++e)
            for (int j = 0; j < rank; ++j)
                want[t * n_expert + e] += static_cast<float>(__half2float(b[e * rank + j]) * p[j]);
    }
    DevBuf da(a.size() * 2), db(b.size() * 2), dx(x.size() * 4), dl(logits.size() * 4), dt(nb * rank * 4);
    cuda_check(cudaMemcpy(da.raw(), a.data(), a.size() * 2, cudaMemcpyHostToDevice), "a");
    cuda_check(cudaMemcpy(db.raw(), b.data(), b.size() * 2, cudaMemcpyHostToDevice), "b");
    cuda_check(cudaMemcpy(dx.raw(), x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    cuda_check(cudaMemcpy(dl.raw(), logits.data(), logits.size() * 4, cudaMemcpyHostToDevice), "l");
    kern::k_gate_project<<<dim3(rank, nb), 128>>>(static_cast<const __half*>(da.raw()), dx.as<float>(), dt.as<float>(),
                                                  d, rank);
    kern::k_gate_expand<<<nb, 256>>>(static_cast<const __half*>(db.raw()), dt.as<float>(), dl.as<float>(), n_expert,
                                     rank);
    cuda_check(cudaMemcpy(logits.data(), dl.raw(), logits.size() * 4, cudaMemcpyDeviceToHost), "out");
    double worst = 0.0;
    for (size_t i = 0; i < want.size(); ++i)
        worst = std::max(worst, static_cast<double>(std::fabs(want[i] - logits[i])));
    if (worst > 1e-3) {
        std::fprintf(stderr, "gate kernels: nb %d d %d rank %d: max difference %g\n", nb, d, rank, worst);
        return 1;
    }
    return 0;
}

}  // namespace

int main() {
    int bad = 0;
    for (int nb = 1; nb <= 8; ++nb) bad += check(nb, 2560, 64, 256);
    bad += check(3, 2048, 16, 128);
    std::printf("cuda gate kernels: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
