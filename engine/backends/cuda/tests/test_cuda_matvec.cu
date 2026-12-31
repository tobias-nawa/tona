// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Tensor-Core and multi-row matvecs (kernels/matvec_mma.h, matvec_q8_rows.h, matvec_rows.h) and the production
// dispatch (launch_matvec) against the kernels they replace, bit for bit, for NVFP4, Q8_0, IQ2_XXS and BF16 at
// NB = 1..8, on random weights. Needs the GPU, no model file. With --bench: GB/s of every variant on the Bolt shapes.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/matvec/matvec_q8_rows.h"
#include "backends/cuda/kernels/matvec/matvec_rows.h"
#include "backends/cuda/kernels/matvec/matvec_wide.h"
#include "backends/cuda/kernels/tu/matvec_impl.h"
#include "gguf/gguf.h"

namespace {

using namespace tona::cuda;

std::mt19937 rng(1234);

uint16_t f16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

void patch_f16_scales(uint8_t* p, int blk, int n, int off, std::uniform_real_distribution<float>& d) {
    for (int b = 0; b < n; b++) {
        const uint16_t h = f16_bits(d(rng));
        std::memcpy(p + b * blk + off, &h, 2);
    }
}

int blk_stride(uint32_t type) {
    switch (type) {
        case 8:
            return 34;
        case 16:
            return 66;
        case 17:
            return 74;
        case 18:
            return 98;
        case 19:
            return 50;
        case 21:
            return 110;
        case 22:
            return 82;
        default:
            return 18;
    }
}

void patch_iq1m_scales(uint8_t* p, int k, std::uniform_real_distribution<float>& d) {
    for (int b = 0; b < k / 256; b++) {
        const uint16_t h = f16_bits(d(rng));
        for (int s = 0; s < 4; s++) {
            uint16_t v = 0;
            std::memcpy(&v, p + b * 56 + 48 + 2 * s, 2);
            v = static_cast<uint16_t>((v & 0x0FFFu) | (((h >> (4 * s)) & 0xFu) << 12));
            std::memcpy(p + b * 56 + 48 + 2 * s, &v, 2);
        }
    }
}

void patch_row_scales(uint32_t type, uint8_t* p, int k, std::uniform_int_distribution<int>& byte,
                      std::uniform_int_distribution<int>& sc, std::uniform_real_distribution<float>& d) {
    if (type == 40) {
        for (int b = 0; b < k / 64; b++)
            for (int s = 0; s < 4; s++) p[b * 36 + s] = (uint8_t)sc(rng);
        return;
    }
    if (type == 30) {
        for (int i = 0; i < k; i++) {
            const float f = d(rng) * (byte(rng) < 128 ? -1.0f : 1.0f);
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            const uint16_t h = (uint16_t)(u >> 16);
            std::memcpy(p + 2 * i, &h, 2);
        }
        return;
    }
    if (type == 13) {
        patch_f16_scales(p, 176, k / 256, 0, d);
        patch_f16_scales(p, 176, k / 256, 2, d);
        return;
    }
    if (type == 14) {
        patch_f16_scales(p, 210, k / 256, 208, d);
        return;
    }
    if (type == 29) {
        patch_iq1m_scales(p, k, d);
        return;
    }
    const int n = (type == 8 || type == 20) ? k / 32 : type == 42 ? k / 64 : k / 256;
    patch_f16_scales(p, blk_stride(type), n, 0, d);
}

// Random rows of a block format; scales finite and small
std::vector<uint8_t> random_rows(uint32_t type, int64_t rows, int k) {
    const int64_t rb = tona::type_row_bytes(type, k);
    std::vector<uint8_t> w((size_t)(rb * rows));
    std::uniform_int_distribution<int> byte(0, 255), sc(0x20, 0x48);
    std::uniform_real_distribution<float> d(0.001f, 0.02f);
    for (auto& v : w) v = (uint8_t)byte(rng);
    for (int64_t r = 0; r < rows; r++) patch_row_scales(type, w.data() + r * rb, k, byte, sc, d);
    return w;
}

struct Case {
    DevBuf w, xf, xq, meta, y_old, y_new;
    kern::MatvecArgs a{};
};

void setup(Case& c, uint32_t type, int rows, int k, int nx, int64_t n_mats = 1) {
    const std::vector<uint8_t> w = random_rows(type, rows * n_mats, k);
    c.w.alloc(w.size());
    cuda_check(cudaMemcpy(c.w.raw(), w.data(), w.size(), cudaMemcpyHostToDevice), "w");
    std::vector<float> x((size_t)nx * k);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x) v = nd(rng);
    c.xf.alloc(x.size() * 4), c.xq.alloc(x.size()), c.meta.alloc(x.size() / 32 * sizeof(kern::Q8Meta));
    cuda_check(cudaMemcpy(c.xf.raw(), x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    kern::launch_quantize_q8(c.xf.as<float>(), c.xq.as<int8_t>(), c.meta.as<kern::Q8Meta>(), k, nx, nullptr);
    c.y_old.alloc((size_t)nx * rows * 4), c.y_new.alloc((size_t)nx * rows * 4);
    c.a.w = c.w.as<uint8_t>(), c.a.xq = c.xq.as<int8_t>(), c.a.meta = c.meta.as<kern::Q8Meta>();
    c.a.xf = c.xf.as<float>();
    c.a.row_bytes = tona::type_row_bytes(type, k), c.a.exp_bytes = c.a.row_bytes * rows;
    c.a.k = k, c.a.out_rows = rows, c.a.n_used = 1, c.a.x_div = 1;
}

template <uint32_t T, int NB>
void old_dense(const kern::MatvecArgs& a) {
    if constexpr (T == 30)
        kern::dispatch_f16_v8_nb<true, NB>(a, nullptr);
    else
        kern::dispatch_q8_lanes<T, NB>(a, nullptr);
}

template <uint32_t T, int NB>
void new_dense(const kern::MatvecArgs& a) {
    if constexpr (T == 30)
        kern::dispatch_f16_v8_rows<true, NB>(a, nullptr);
    else if constexpr (T == 16)
        kern::dispatch_q8_rows<T, NB, 1>(a, nullptr);
    else
        kern::mma::launch_staged<T>(a, nullptr);
}

template <uint32_t T, int NB, int R>
void rows_dense(const kern::MatvecArgs& a) {
    if constexpr (T == 30)
        kern::dispatch_f16_v8_rows<true, NB>(a, nullptr);
    else
        kern::dispatch_q8_rows<T, NB, R>(a, nullptr);
}

template <uint32_t T, int NB>
void production(const kern::MatvecArgs& a) {
    kern::launch_matvec(T, a, nullptr);
}

using Fn = void (*)(const kern::MatvecArgs&);
// the replaced kernel; Tensor Cores (BF16: 4 rows per block, IQ2_XXS: 1 row); 2 and 4 rows per lane group;
// launch_matvec
constexpr int kVariants = 5;
template <uint32_t T>
Fn pick(int v, int nb) {
    static const Fn f[kVariants][8] = {
        {old_dense<T, 1>, old_dense<T, 2>, old_dense<T, 3>, old_dense<T, 4>, old_dense<T, 5>, old_dense<T, 6>,
         old_dense<T, 7>, old_dense<T, 8>},
        {new_dense<T, 1>, new_dense<T, 2>, new_dense<T, 3>, new_dense<T, 4>, new_dense<T, 5>, new_dense<T, 6>,
         new_dense<T, 7>, new_dense<T, 8>},
        {rows_dense<T, 1, 2>, rows_dense<T, 2, 2>, rows_dense<T, 3, 2>, rows_dense<T, 4, 2>, rows_dense<T, 5, 2>,
         rows_dense<T, 6, 2>, rows_dense<T, 7, 2>, rows_dense<T, 8, 2>},
        {rows_dense<T, 1, 4>, rows_dense<T, 2, 4>, rows_dense<T, 3, 4>, rows_dense<T, 4, 4>, rows_dense<T, 5, 4>,
         rows_dense<T, 6, 4>, rows_dense<T, 7, 4>, rows_dense<T, 8, 4>},
        {production<T, 1>, production<T, 2>, production<T, 3>, production<T, 4>, production<T, 5>, production<T, 6>,
         production<T, 7>, production<T, 8>}};
    return f[v][nb - 1];
}

int compare(const Case& c, size_t n, const std::string& what) {
    std::vector<uint32_t> a(n), b(n);
    cuda_check(cudaMemcpy(a.data(), c.y_old.raw(), n * 4, cudaMemcpyDeviceToHost), "y old");
    cuda_check(cudaMemcpy(b.data(), c.y_new.raw(), n * 4, cudaMemcpyDeviceToHost), "y new");
    int bad = 0;
    for (size_t i = 0; i < n; i++) bad += a[i] != b[i] ? 1 : 0;
    if (bad) std::printf("FAIL %s: %d of %zu values differ\n", what.c_str(), bad, n);
    return bad ? 1 : 0;
}

double time_ms(const std::function<void()>& f, int reps) {
    f();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < reps; i++) f();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0), cudaEventDestroy(e1);
    return ms / reps;
}

template <uint32_t T>
int check_dense(int rows, int k, bool bench) {
    Case c;
    setup(c, T, rows, k, 8);
    int fails = 0;
    const std::string shape = "type " + std::to_string(T) + " " + std::to_string(rows) + "x" + std::to_string(k);
    for (int nb = 1; nb <= 8; nb++) {
        kern::MatvecArgs a = c.a;
        a.nb = nb;
        a.y = c.y_old.as<float>();
        pick<T>(0, nb)(a);
        for (int v = 1; v < kVariants; v++) {
            a.y = c.y_new.as<float>();
            pick<T>(v, nb)(a);
            cuda_check(cudaDeviceSynchronize(), "dense");
            fails +=
                compare(c, (size_t)nb * rows, shape + " nb " + std::to_string(nb) + " variant " + std::to_string(v));
        }
        if (!bench) continue;
        const double gb = (double)a.row_bytes * rows / 1e9;
        std::printf("BENCH %s nb %d (GB/s):", shape.c_str(), nb);
        for (int v = 0; v < kVariants; v++) std::printf(" %.0f", gb / time_ms([&] { pick<T>(v, nb)(a); }, 50) * 1e3);
        std::printf("\n");
    }
    return fails;
}

// Routed IQ2_XXS experts, distinct random experts per token: one row per warp against R rows per warp
template <int R>
void exp_rows(const kern::MatvecArgs& a, int nw) {
    kern::k_matvec_q8_exp_w32_rows<16, R><<<dim3((a.out_rows + 4 * R - 1) / (4 * R), nw), 128>>>(a);
}

int check_experts(int rows, int k, int n_expert, int n_used, bool per_token, bool bench) {
    Case c;
    const int nb_max = 8;
    setup(c, 16, rows, k, nb_max * n_used, n_expert);
    DevBuf ids((size_t)nb_max * n_used * 4);
    std::vector<int> h, perm(n_expert);
    for (int t = 0; t < nb_max; t++) {
        for (int e = 0; e < n_expert; e++) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        h.insert(h.end(), perm.begin(), perm.begin() + n_used);
    }
    cuda_check(cudaMemcpy(ids.raw(), h.data(), h.size() * 4, cudaMemcpyHostToDevice), "ids");
    const std::function<void(const kern::MatvecArgs&, int)> v[4] = {
        [](const kern::MatvecArgs& a, int nw) {
            kern::k_matvec_q8_exp_w32<16><<<dim3((a.out_rows + 3) / 4, nw), 128>>>(a);
        },
        exp_rows<2>, exp_rows<4>, exp_rows<8>};
    int fails = 0;
    for (int nb : {1, 8}) {
        kern::MatvecArgs a = c.a;
        a.nb = nb, a.n_used = n_used, a.x_div = per_token ? n_used : 1, a.exp_ids = ids.as<int>();
        const int nw = nb * n_used;
        a.y = c.y_old.as<float>();
        v[0](a, nw);
        for (int i = 1; i < 4; i++) {
            a.y = c.y_new.as<float>();
            v[i](a, nw);
            cuda_check(cudaDeviceSynchronize(), "experts");
            fails += compare(c, (size_t)nw * rows,
                             "experts " + std::to_string(rows) + "x" + std::to_string(k) + " nb " + std::to_string(nb) +
                                 " variant " + std::to_string(i));
        }
        if (!bench) continue;
        const double gb = (double)a.row_bytes * rows * nw / 1e9;
        std::printf("BENCH experts %dx%d nb %d (GB/s, 1/2/4/8 rows per warp):", rows, k, nb);
        for (int i = 0; i < 4; i++) std::printf(" %.0f", gb / time_ms([&] { v[i](a, nw); }, 50) * 1e3);
        std::printf("\n");
    }
    return fails;
}

// lut16x8_s8 against lut16_s8 (the decoder it replaced) on random nibbles and random tables
__global__ void k_lut_check(const uint32_t* q, const uint32_t* t, int n, unsigned* bad) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t* tb = t + 4 * (i & 63);
    uint32_t lo, hi;
    kern::lut16x8_s8(q[i], make_uint4(tb[0], tb[1], tb[2], tb[3]), lo, hi);
    const uint32_t rlo = (uint32_t)kern::lut16_s8(q[i] & 0x0F0F0F0Fu, tb[0], tb[1], tb[2], tb[3]);
    const uint32_t rhi = (uint32_t)kern::lut16_s8((q[i] >> 4) & 0x0F0F0F0Fu, tb[0], tb[1], tb[2], tb[3]);
    if (lo != rlo || hi != rhi) atomicAdd(bad, 1u);
}

// IQ2_XXS signs from ALU against the c_kmask3 table they replaced, all 128 sign codes in every position
__global__ void k_iq2_sign_check(unsigned* bad) {
    const uint32_t s7 = threadIdx.x & 127u;
    const uint32_t s = s7 | ((__popc(s7) & 1u) << 7);
    const uint64_t mk = kern::c_kmask3.v[s7];
    if (kern::sign_mask4(s) != static_cast<uint32_t>(mk) || kern::sign_mask4(s >> 4) != static_cast<uint32_t>(mk >> 32))
        atomicAdd(bad, 1u);
}

int check_lut() {
    const int n = 1 << 20;
    std::vector<uint32_t> q(n), t(256);
    for (auto& v : q) v = (uint32_t)rng();
    for (auto& v : t) v = (uint32_t)rng();
    DevBuf dq(n * 4), dt(t.size() * 4), dbad(4);
    cuda_check(cudaMemcpy(dq.raw(), q.data(), n * 4, cudaMemcpyHostToDevice), "q");
    cuda_check(cudaMemcpy(dt.raw(), t.data(), t.size() * 4, cudaMemcpyHostToDevice), "t");
    dbad.zero();
    k_lut_check<<<n / 256, 256>>>(dq.as<uint32_t>(), dt.as<uint32_t>(), n, dbad.as<unsigned>());
    unsigned bad = 0;
    cuda_check(cudaMemcpy(&bad, dbad.raw(), 4, cudaMemcpyDeviceToHost), "bad");
    if (bad) std::printf("FAIL lut16x8_s8: %u of %d words differ from lut16_s8\n", bad, n);
    unsigned bad_sign = 0;
    dbad.zero();
    k_iq2_sign_check<<<1, 128>>>(dbad.as<unsigned>());
    cuda_check(cudaMemcpy(&bad_sign, dbad.raw(), 4, cudaMemcpyDeviceToHost), "bad");
    if (bad_sign) std::printf("FAIL IQ2_XXS signs: %u of 128 codes differ from c_kmask3\n", bad_sign);
    bad += bad_sign;
    return bad ? 1 : 0;
}

template <uint32_t T>
void run_old_q8(const kern::MatvecArgs& a) {
    switch (a.nb) {
        case 1:
            kern::dispatch_q8_lanes<T, 1>(a, nullptr);
            return;
        case 2:
            kern::dispatch_q8_lanes<T, 2>(a, nullptr);
            return;
        case 3:
            kern::dispatch_q8_lanes<T, 3>(a, nullptr);
            return;
        case 4:
            kern::dispatch_q8_lanes<T, 4>(a, nullptr);
            return;
        default:
            kern::dispatch_q8_lanes<T, 8>(a, nullptr);
            return;
    }
}

template <uint32_t T>
int check_dense_kquant(int rows, int k, bool bench) {
    Case c;
    setup(c, T, rows, k, 8);
    int fails = 0;
    const std::string shape = "kquant " + std::to_string(T) + " " + std::to_string(rows) + "x" + std::to_string(k);
    for (int nb : {1, 2, 3, 4, 8}) {
        kern::MatvecArgs a = c.a;
        a.nb = nb;
        a.y = c.y_old.as<float>();
        run_old_q8<T>(a);
        a.y = c.y_new.as<float>();
        kern::launch_matvec(T, a, nullptr);
        cuda_check(cudaDeviceSynchronize(), "kquant");
        fails += compare(c, (size_t)nb * rows, shape + " nb " + std::to_string(nb));
        if (!bench) continue;
        const double gb = (double)a.row_bytes * rows / 1e9;
        const double old_bw = gb / time_ms([&] { run_old_q8<T>(a); }, 50) * 1e3;
        const double new_bw = gb / time_ms([&] { kern::launch_matvec(T, a, nullptr); }, 50) * 1e3;
        std::printf("BENCH %s nb %d (GB/s): old %.0f -> new %.0f\n", shape.c_str(), nb, old_bw, new_bw);
    }
    return fails;
}

template <uint32_t T>
int check_exp_type(int rows, int k, int n_expert, int n_used, bool per_token, bool bench) {
    Case c;
    setup(c, T, rows, k, 4 * n_used, n_expert);
    DevBuf ids((size_t)4 * n_used * 4);
    std::vector<int> h, perm(n_expert);
    for (int t = 0; t < 4; t++) {
        for (int e = 0; e < n_expert; e++) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        h.insert(h.end(), perm.begin(), perm.begin() + n_used);
    }
    cuda_check(cudaMemcpy(ids.raw(), h.data(), h.size() * 4, cudaMemcpyHostToDevice), "ids");
    auto run_old = [&](const kern::MatvecArgs& a, int nw) {
        if constexpr (T == 14)
            kern::k_q6k_exp_smem<<<dim3((a.out_rows + 3) / 4, nw), 128>>>(a);
        else if constexpr (T == 20 || T == 42)
            kern::k_matvec_q8_exp<T, 8><<<dim3((a.out_rows + 7) / 8, nw), 64>>>(a);
        else
            kern::k_matvec_q8_exp_w32<T><<<dim3((a.out_rows + 3) / 4, nw), 128>>>(a);
    };
    int fails = 0;
    for (int nb : {1, 4}) {
        kern::MatvecArgs a = c.a;
        a.nb = nb, a.n_used = n_used, a.x_div = per_token ? n_used : 1, a.exp_ids = ids.as<int>();
        const int nw = nb * n_used;
        a.y = c.y_old.as<float>();
        run_old(a, nw);
        a.y = c.y_new.as<float>();
        kern::launch_matvec(T, a, nullptr);
        cuda_check(cudaDeviceSynchronize(), "exp_type");
        fails += compare(c, (size_t)nw * rows, "exp type " + std::to_string(T) + " nb " + std::to_string(nb));
        if (!bench) continue;
        const double gb = (double)a.row_bytes * rows * nw / 1e9;
        const double old_bw = gb / time_ms([&] { run_old(a, nw); }, 40) * 1e3;
        const double new_bw = gb / time_ms([&] { kern::launch_matvec(T, a, nullptr); }, 40) * 1e3;
        std::printf("BENCH exp type %u %dx%d nb %d (GB/s): old %.0f -> new %.0f\n", T, rows, k, nb, old_bw, new_bw);
    }
    return fails;
}

// Experts in mapped host memory (at a skewed address) against the same experts in VRAM: bit-identical outputs
template <uint32_t T>
int check_host_rows(int rows, int k, int n_expert, int n_used) {
    Case c;
    const int nb_max = 8;
    setup(c, T, rows, k, nb_max * n_used, n_expert);
    const size_t eb = (size_t)c.a.exp_bytes, bytes = eb * (size_t)n_expert;
    void* host = nullptr;
    cuda_check(cudaHostAlloc(&host, bytes + 64, cudaHostAllocMapped), "host experts");
    uint8_t* hp = static_cast<uint8_t*>(host) + 6;  // an expert tensor starts at any even offset of the file
    cuda_check(cudaMemcpy(hp, c.w.raw(), bytes, cudaMemcpyDeviceToHost), "host copy");
    uint8_t* hd = nullptr;
    cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&hd), hp, 0), "host pointer");
    std::vector<const uint8_t*> tab((size_t)n_expert);
    for (int e = 0; e < n_expert; e++)
        tab[(size_t)e] = e % 2 == 0 ? c.w.as<uint8_t>() + (size_t)e * eb : hd + (size_t)e * eb;  // host ids interleaved
    DevBuf table((size_t)n_expert * sizeof(void*)), ids((size_t)nb_max * n_used * 4);
    cuda_check(cudaMemcpy(table.raw(), tab.data(), tab.size() * 8, cudaMemcpyHostToDevice), "table");
    std::vector<int> h;  // distinct experts per token, spread over the VRAM and the host half
    for (int t = 0; t < nb_max; t++)
        for (int j = 0; j < n_used; j++) h.push_back((j * 7 + t * 13) % n_expert);
    cuda_check(cudaMemcpy(ids.raw(), h.data(), h.size() * 4, cudaMemcpyHostToDevice), "ids");
    int fails = 0;
    for (int nb : {1, 2, 8}) {
        kern::MatvecArgs a = c.a;
        a.nb = nb, a.n_used = n_used, a.x_div = n_used, a.exp_ids = ids.as<int>();
        const int nw = nb * n_used;
        a.y = c.y_old.as<float>();
        kern::dispatch_q8_exp<T>(a, nw, nullptr);
        a.y = c.y_new.as<float>(), a.w = nullptr, a.exp_ptrs = reinterpret_cast<const uint8_t* const*>(table.raw());
        a.host_lo = hd, a.host_hi = hd + bytes;
        const long launches0 = kern::host_rows_launches().load();
        kern::dispatch_q8_exp<T>(a, nw, nullptr);
        cuda_check(cudaDeviceSynchronize(), "host rows");
        fails += compare(c, (size_t)nw * rows, "host rows type " + std::to_string(T) + " nb " + std::to_string(nb));
        fails += kern::host_rows_launches().load() == launches0 ? (std::puts("staged kernel not launched"), 1) : 0;
    }
    cudaFreeHost(host);
    return fails;
}
}  // namespace
int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int fails = check_lut();
    fails += check_dense<40>(18560, 4096, bench);                  // Bolt ssm_in
    fails += check_dense<40>(4096, 8192, bench);                   // Bolt ssm_out
    fails += check_dense<40>(12288, 4096, bench);                  // drafter gate, up
    fails += check_dense<40>(4096, 12288, bench);                  // drafter down
    fails += check_dense<40>(1000, 512, bench);                    // L = 8, rows not a multiple of 16
    fails += check_dense<40>(8200, 1024, bench);                   // 2 tiles per block, last block partial
    fails += check_dense<40>(1000, 1024, bench);                   // 4 tiles per block, last block partial
    fails += check_dense<8>(4096, 4096, bench);                    // Bolt attention q, o
    fails += check_dense<8>(1024, 4096, bench);                    // Bolt latent down
    fails += check_dense<8>(4096, 1024, bench);                    // Bolt latent up
    fails += check_dense<8>(131072, 4096, bench);                  // LM head
    fails += check_dense<16>(5376, 4096, bench);                   // Bolt shared expert up
    fails += check_dense<16>(4096, 5376, bench);                   // Bolt shared expert down
    fails += check_dense<30>(4096, 4096, bench);                   // drafter q, o (BF16)
    fails += check_dense<30>(256, 4096, bench);                    // drafter k, v
    fails += check_dense<30>(1027, 4096, bench);                   // rows not a multiple of 4
    fails += check_dense_kquant<14>(3075, 2304, bench);            // Inkling Q6_K attn (odd n_sb, partial blk)
    fails += check_experts(2048, 1024, 496, 9, true, bench);       // Bolt expert up (input per token)
    fails += check_experts(1024, 2048, 496, 9, false, bench);      // Bolt expert down (input per item)
    fails += check_exp_type<14>(2048, 512, 64, 8, false, bench);   // Ornith Q6_K down_exps
    fails += check_exp_type<20>(2304, 1152, 64, 8, false, bench);  // Inkling IQ4_NL down_exps
    fails += check_exp_type<42>(2304, 1152, 64, 8, false, bench);  // Inkling Q2_0 down_exps
    fails += check_exp_type<17>(2304, 2304, 64, 8, true, bench);   // Inkling IQ2_XS gate_up
    fails += check_exp_type<18>(2304, 2304, 64, 8, true, bench);   // Inkling IQ3_XXS gate_up
    fails += check_exp_type<19>(2304, 2304, 64, 8, true, bench);   // Inkling IQ1_S gate_up
    fails += check_exp_type<21>(2304, 2304, 64, 8, true, bench);   // Inkling IQ3_S gate_up
    fails += check_exp_type<22>(2304, 2304, 64, 8, true, bench);   // Inkling IQ2_S gate_up
    fails += check_exp_type<29>(2304, 2304, 64, 8, true, bench);   // IQ1_M gate_up
    fails += check_host_rows<21>(1000, 2304, 64, 8);               // IQ3_S gate_up, partial last block, half in host
    fails += check_host_rows<20>(2304, 1152, 64, 8);               // Inkling IQ4_NL down_exps
    fails += check_host_rows<42>(2304, 1152, 64, 8);               // Inkling Q2_0 down_exps, 4 rows per group
    std::printf(fails ? "test_cuda_matvec: %d FAILED\n" : "test_cuda_matvec: ok\n", fails);
    return fails ? 1 : 0;
}
