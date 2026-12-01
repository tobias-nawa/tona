// k_gemm_rows_nt: a row of C is the same bits whatever M is (the property cuBLASLt does not give for thin shapes), and
// close to a double-precision dot product. Needs a GPU; run by hand or by `just test-gpu`.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "backends/cuda/kernels/gemm_rows.h"

namespace {

bool ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    return false;
}

std::vector<float> run(const __half* a, const __half* w, int m, int n, int k, int row0) {
    float* c = nullptr;
    std::vector<float> out(static_cast<size_t>(m) * n);
    cudaMalloc(&c, out.size() * sizeof(float));
    tona::cuda::kern::launch_gemm_rows_nt({a + static_cast<size_t>(row0) * k, w, c, m, n, k}, nullptr);
    cudaMemcpy(out.data(), c, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(c);
    return out;
}

}  // namespace

int main() {
    const int m = 77, n = 32, k = 2048;
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.f, 1.f);
    std::vector<__half> ha(static_cast<size_t>(m) * k), hw(static_cast<size_t>(n) * k);
    for (auto& x : ha) x = __float2half(dist(rng));
    for (auto& x : hw) x = __float2half(dist(rng) * 0.05f);
    __half *da = nullptr, *dw = nullptr;
    if (!ok(cudaMalloc(&da, ha.size() * 2), "malloc a") || !ok(cudaMalloc(&dw, hw.size() * 2), "malloc w")) return 1;
    cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);

    const std::vector<float> whole = run(da, dw, m, n, k, 0);
    int bad = 0;
    for (int cut : {1, 3, 4, 5, 16, 33, 76}) {
        const std::vector<float> tail = run(da, dw, m - cut, n, k, cut);
        for (size_t i = 0; i < tail.size(); ++i) bad += tail[i] != whole[static_cast<size_t>(cut) * n + i];
    }
    double worst = 0;
    for (int t = 0; t < m; ++t) {
        for (int o = 0; o < n; ++o) {
            double ref = 0;
            for (int i = 0; i < k; ++i)
                ref += static_cast<double>(__half2float(ha[static_cast<size_t>(t) * k + i])) *
                       static_cast<double>(__half2float(hw[static_cast<size_t>(o) * k + i]));
            worst = std::max(worst, std::fabs(ref - whole[static_cast<size_t>(t) * n + o]));
        }
    }
    std::printf("gemm_rows: %d values differ between whole and cut, worst |d| against double %.3e\n", bad, worst);
    cudaFree(da);
    cudaFree(dw);
    return bad == 0 && worst < 1e-3 ? 0 : 1;
}
