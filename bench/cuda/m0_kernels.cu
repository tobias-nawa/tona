// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// M0 Kernels benchmark and verification driver for NVIDIA CUDA (#40).
// Build: g++ -O3 -std=c++20 -ffp-contract=off -Iengine -c engine/model/quant.cpp -o quant.o
//        nvcc -O3 -std=c++20 -arch=sm_120 -Iengine -Ibench/cuda bench/cuda/m0_kernels.cu quant.o -o m0_kernels
// Run:   CUDA_VISIBLE_DEVICES=0 ./m0_kernels [verify|bench|all] [reps]
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "m0_attn.h"
#include "m0_deltanet.h"
#include "m0_matvec.h"
#include "m0_verify.h"

namespace tona::cuda_m0 {

template <class F>
static float timed_gpu_ms(F fn) {
    cudaEvent_t a = nullptr;
    cudaEvent_t b = nullptr;
    M0_CHECK(cudaEventCreate(&a));
    M0_CHECK(cudaEventCreate(&b));
    M0_CHECK(cudaEventRecord(a));
    fn();
    M0_CHECK(cudaEventRecord(b));
    M0_CHECK(cudaEventSynchronize(b));
    float ms = 0.0f;
    M0_CHECK(cudaEventElapsedTime(&ms, a, b));
    M0_CHECK(cudaEventDestroy(a));
    M0_CHECK(cudaEventDestroy(b));
    return ms;
}

static const QuantSpec& find_spec(uint32_t type) {
    for (const auto& qs : kAllFormats) {
        if (qs.type == type) return qs;
    }
    fprintf(stderr, "unknown type %u\n", type);
    exit(3);
}

static void bench_one_matvec(const char* group, uint32_t type, int k, int out_rows, int n_exp, int reps) {
    const QuantSpec& qs = find_spec(type);
    const int64_t row_bytes = static_cast<int64_t>(k / qs.block_elems) * qs.block_bytes;
    const int64_t exp_bytes = row_bytes * out_rows;
    const int64_t total_w_bytes = exp_bytes * n_exp;
    // Rotate over enough matrices to exceed the 32 MiB L2 cache so every timed run reads GDDR7.
    const int copies = static_cast<int>(std::max<int64_t>(1, (96ull << 20) / std::max<int64_t>(total_w_bytes, 1)));
    const size_t alloc_w = static_cast<size_t>(total_w_bytes) * copies;

    uint8_t* d_w = nullptr;
    float* d_xf = nullptr;
    int8_t* d_xq = nullptr;
    Q8Meta* d_meta = nullptr;
    float* d_y = nullptr;
    M0_CHECK(cudaMalloc(&d_w, alloc_w));
    M0_CHECK(cudaMemset(d_w, 0x22, alloc_w));
    const size_t max_x = static_cast<size_t>(n_exp) * 8 * k;
    M0_CHECK(cudaMalloc(&d_xf, max_x * sizeof(float)));
    M0_CHECK(cudaMalloc(&d_xq, max_x));
    M0_CHECK(cudaMalloc(&d_meta, (max_x / 32) * sizeof(Q8Meta)));
    M0_CHECK(cudaMalloc(&d_y, static_cast<size_t>(n_exp) * 8 * out_rows * sizeof(float)));
    M0_CHECK(cudaMemset(d_xf, 0, max_x * sizeof(float)));
    M0_CHECK(cudaMemset(d_xq, 1, max_x));
    M0_CHECK(cudaMemset(d_meta, 0, (max_x / 32) * sizeof(Q8Meta)));

    const int inner = std::max(copies, 16);
    for (int nb : {1, 2, 4, 8}) {
        MatvecArgs a{d_w, d_xq, d_meta, d_xf, d_y, row_bytes, exp_bytes, k, out_rows, n_exp, nb};
        for (int w = 0; w < 4; ++w) launch_matvec(type, a);
        M0_CHECK(cudaDeviceSynchronize());
        for (int r = 0; r < reps; ++r) {
            float ms = timed_gpu_ms([&] {
                for (int i = 0; i < inner; ++i) {
                    a.w = d_w + static_cast<size_t>(i % copies) * total_w_bytes;
                    launch_matvec(type, a);
                }
            });
            const double us = (ms * 1e3) / inner;
            const double gbps = static_cast<double>(total_w_bytes) / (us * 1e3);
            printf(
                "{\"test\":\"mv\",\"group\":\"%s\",\"format\":\"%s\",\"shape\":\"%dx%dx%d\",\"nb\":%d,"
                "\"us\":%.4f,\"gbps\":%.3f}\n",
                group, qs.name, n_exp, k, out_rows, nb, us, gbps);
            fflush(stdout);
        }
    }
    M0_CHECK(cudaFree(d_y));
    M0_CHECK(cudaFree(d_meta));
    M0_CHECK(cudaFree(d_xq));
    M0_CHECK(cudaFree(d_xf));
    M0_CHECK(cudaFree(d_w));
}

static void bench_gqa_suite(int reps) {
    struct Cfg {
        const char* label;
        int nh;
        int nkv;
        int ctx;
        int splits;
    };
    const Cfg cfgs[] = {
        {"ornith", 16, 2, 512, 18}, {"ornith", 16, 2, 32768, 144}, {"ornith", 16, 2, 131072, 144},
        {"coder", 24, 2, 512, 18},  {"coder", 24, 2, 32768, 144},  {"coder", 24, 2, 131072, 144},
    };
    const int hd = 256;
    const int ns = hd / 32;
    const int64_t kv_row = 2ll * (2 * hd + 2 * ns * 4);
    const size_t max_kv = static_cast<size_t>(131072) * kv_row;
    float *dq, *dpo, *dpml, *dout;
    uint8_t* dkv;
    M0_CHECK(cudaMalloc(&dq, 24 * hd * 4));
    M0_CHECK(cudaMalloc(&dkv, max_kv));
    M0_CHECK(cudaMalloc(&dpo, static_cast<size_t>(24) * 144 * hd * 4));
    M0_CHECK(cudaMalloc(&dpml, static_cast<size_t>(24) * 144 * 2 * 4));
    M0_CHECK(cudaMalloc(&dout, 24 * hd * 4));
    M0_CHECK(cudaMemset(dq, 0, 24 * hd * 4));
    M0_CHECK(cudaMemset(dkv, 1, max_kv));

    for (const auto& c : cfgs) {
        AttnArgs a{dq, dkv, dpo, dpml, dout, c.nh, c.nkv, hd, c.ctx, c.splits};
        for (int w = 0; w < 4; ++w) launch_gqa_decode(a);
        M0_CHECK(cudaDeviceSynchronize());
        const int inner = (c.ctx >= 32768) ? 20 : 200;
        const double bytes = static_cast<double>(c.ctx) * kv_row;
        for (int r = 0; r < reps; ++r) {
            float ms = timed_gpu_ms([&] {
                for (int i = 0; i < inner; ++i) launch_gqa_decode(a);
            });
            const double us = (ms * 1e3) / inner;
            const double gbps = bytes / (us * 1e3);
            printf("{\"test\":\"gqa\",\"model\":\"%s\",\"ctx\":%d,\"us\":%.4f,\"gbps\":%.3f}\n", c.label, c.ctx, us,
                   gbps);
            fflush(stdout);
        }
    }
    M0_CHECK(cudaFree(dout));
    M0_CHECK(cudaFree(dpml));
    M0_CHECK(cudaFree(dpo));
    M0_CHECK(cudaFree(dkv));
    M0_CHECK(cudaFree(dq));
}

static void bench_deltanet_and_ops(int reps) {
    struct DnCfg {
        const char* label;
        int kh;
        int vh;
    };
    const DnCfg cfgs[] = {{"ornith", 16, 32}, {"coder", 16, 48}};
    const int S = 128;
    const int max_vh = 48;
    const int copies = 32;  // 32 x 3 MiB = 96 MiB to bypass 32 MiB L2 cache
    float *dq, *dk, *dv, *dz, *dbet, *dalp, *ddtb, *dal, *dnw, *dst, *dod;
    M0_CHECK(cudaMalloc(&dq, 8 * 16 * S * 4));
    M0_CHECK(cudaMalloc(&dk, 8 * 16 * S * 4));
    M0_CHECK(cudaMalloc(&dv, 8 * max_vh * S * 4));
    M0_CHECK(cudaMalloc(&dz, 8 * max_vh * S * 4));
    M0_CHECK(cudaMalloc(&dbet, 8 * max_vh * 4));
    M0_CHECK(cudaMalloc(&dalp, 8 * max_vh * 4));
    M0_CHECK(cudaMalloc(&ddtb, max_vh * 4));
    M0_CHECK(cudaMalloc(&dal, max_vh * 4));
    M0_CHECK(cudaMalloc(&dnw, S * 4));
    M0_CHECK(cudaMalloc(&dst, static_cast<size_t>(copies) * max_vh * S * S * 4));
    M0_CHECK(cudaMalloc(&dod, 8 * max_vh * S * 4));
    M0_CHECK(cudaMemset(dst, 0, static_cast<size_t>(copies) * max_vh * S * S * 4));
    M0_CHECK(cudaMemset(dq, 0, 8 * 16 * S * 4));
    M0_CHECK(cudaMemset(dk, 0, 8 * 16 * S * 4));
    M0_CHECK(cudaMemset(dv, 0, 8 * max_vh * S * 4));
    M0_CHECK(cudaMemset(dz, 0, 8 * max_vh * S * 4));
    M0_CHECK(cudaMemset(dbet, 0, 8 * max_vh * 4));
    M0_CHECK(cudaMemset(dalp, 0, 8 * max_vh * 4));
    M0_CHECK(cudaMemset(ddtb, 0, max_vh * 4));
    M0_CHECK(cudaMemset(dal, 0, max_vh * 4));
    M0_CHECK(cudaMemset(dnw, 0, S * 4));

    for (const auto& c : cfgs) {
        const size_t st_elems = static_cast<size_t>(c.vh) * S * S;
        const double st_rw_bytes = 2.0 * st_elems * sizeof(float);
        for (int nb : {1, 4, 8}) {
            DeltaNetArgs a{dq, dk, dv, dz, dbet, dalp, ddtb, dal, dnw, dst, dod, c.kh, c.vh, S, nb, 1e-6f};
            for (int w = 0; w < 4; ++w) launch_deltanet(a);
            M0_CHECK(cudaDeviceSynchronize());
            for (int r = 0; r < reps; ++r) {
                float ms = timed_gpu_ms([&] {
                    for (int i = 0; i < copies; ++i) {
                        a.state = dst + static_cast<size_t>(i) * st_elems;
                        launch_deltanet(a);
                    }
                });
                const double us = (ms * 1e3) / copies;
                printf("{\"test\":\"dn\",\"model\":\"%s\",\"nb\":%d,\"us\":%.4f,\"gbps\":%.3f}\n", c.label, nb, us,
                       st_rw_bytes / (us * 1e3));
                fflush(stdout);
            }
        }
    }

    // Fused RMSNorm+RoPE (24 heads x 256) and SiLU-mul (10 x 1024 = 10240)
    float *rx, *rw, *g1, *g2, *go;
    M0_CHECK(cudaMalloc(&rx, 24 * 256 * 4));
    M0_CHECK(cudaMalloc(&rw, 256 * 4));
    M0_CHECK(cudaMalloc(&g1, 16384 * 4));
    M0_CHECK(cudaMalloc(&g2, 16384 * 4));
    M0_CHECK(cudaMalloc(&go, 16384 * 4));
    M0_CHECK(cudaMemset(rx, 0, 24 * 256 * 4));
    M0_CHECK(cudaMemset(rw, 0, 256 * 4));
    for (int r = 0; r < reps; ++r) {
        float ms1 = timed_gpu_ms([&] {
            for (int i = 0; i < 500; ++i) k_rmsnorm_rope<<<24, 256>>>({rx, rw, 24, 256, 64, 1024, 1e6f, 1e-6f});
        });
        float ms2 = timed_gpu_ms([&] {
            for (int i = 0; i < 500; ++i) k_silu_mul<<<40, 256>>>(g1, g2, go, 10240);
        });
        printf("{\"test\":\"op\",\"var\":\"rmsnorm_rope_24x256\",\"us\":%.4f}\n", (ms1 * 1e3) / 500.0);
        printf("{\"test\":\"op\",\"var\":\"silu_mul_10240\",\"us\":%.4f}\n", (ms2 * 1e3) / 500.0);
        fflush(stdout);
    }
    for (float* p : {dq, dk, dv, dz, dbet, dalp, ddtb, dal, dnw, dst, dod, rx, rw, g1, g2, go}) M0_CHECK(cudaFree(p));
}

static void run_all_benchmarks(int reps) {
    for (uint32_t t : {1u, 30u, 8u, 12u, 14u}) {
        bench_one_matvec("dense", t, 4096, 4096, 1, reps);
        bench_one_matvec("dense", t, 2048, 6144, 1, reps);
    }
    // Ornith active experts: 8 x (2048 -> 512) gate/up and 8 x (512 -> 2048) down
    for (uint32_t t : {12u, 14u}) {
        bench_one_matvec("exp_ornith_gu", t, 2048, 512, 8, reps);
        bench_one_matvec("exp_ornith_dn", t, 512, 2048, 8, reps);
    }
    // Coder active experts: 10 x (2560 -> 1024) gate/up and 10 x (1024 -> 2560) down
    for (uint32_t t : {12u, 14u, 20u, 23u, 18u, 21u, 22u, 16u, 42u}) {
        bench_one_matvec("exp_coder_gu", t, 2560, 1024, 10, reps);
        bench_one_matvec("exp_coder_dn", t, 1024, 2560, 10, reps);
    }
    bench_gqa_suite(reps);
    bench_deltanet_and_ops(reps);
}

}  // namespace tona::cuda_m0

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    const int reps = argc > 2 ? atoi(argv[2]) : 7;
    tona::cuda_m0::upload_quant_tables();
    if (mode == "verify" || mode == "all") {
        tona::cuda_m0::verify_dequant_all();
        tona::cuda_m0::verify_matvec_all();
        tona::cuda_m0::verify_seq_kernels();
    }
    if (mode == "bench" || mode == "all") {
        tona::cuda_m0::run_all_benchmarks(reps);
    }
    return 0;
}
