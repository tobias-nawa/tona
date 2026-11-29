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

#include "backend/cuda/device.h"
#include "backend/cuda/kernels/matvec.h"
#include "backend/cuda/kernels/matvec_q8_rows.h"
#include "backend/cuda/kernels/matvec_rows.h"
#include "model/gguf.h"

namespace {

using namespace tona::cuda;

std::mt19937 rng(1234);

uint16_t f16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

// Random rows of a block format; scales finite and small
std::vector<uint8_t> random_rows(uint32_t type, int64_t rows, int k) {
    const int64_t rb = tona::type_row_bytes(type, k);
    std::vector<uint8_t> w((size_t)(rb * rows));
    std::uniform_int_distribution<int> byte(0, 255), sc(0x20, 0x48);
    std::uniform_real_distribution<float> d(0.001f, 0.02f);
    for (auto& v : w) v = (uint8_t)byte(rng);
    for (int64_t r = 0; r < rows; r++) {
        uint8_t* p = w.data() + r * rb;
        if (type == 40)
            for (int b = 0; b < k / 64; b++)
                for (int s = 0; s < 4; s++) p[b * 36 + s] = (uint8_t)sc(rng);
        if (type == 8 || type == 16) {
            const int blk = type == 8 ? 34 : 66, n = type == 8 ? k / 32 : k / 256;
            for (int b = 0; b < n; b++) {
                const uint16_t h = f16_bits(d(rng));
                std::memcpy(p + b * blk, &h, 2);
            }
        }
        if (type == 30)
            for (int i = 0; i < k; i++) {
                const float f = d(rng) * (byte(rng) < 128 ? -1.0f : 1.0f);
                uint32_t u = 0;
                std::memcpy(&u, &f, 4);
                const uint16_t h = (uint16_t)(u >> 16);
                std::memcpy(p + 2 * i, &h, 2);
            }
    }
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

constexpr int kExpVariants = 7;

// Routed IQ2_XXS experts, distinct random experts per token: one row per warp against R rows per warp
template <int R>
void exp_rows(const kern::MatvecArgs& a, int nw) {
    kern::k_matvec_q8_exp_w32_rows<16, R><<<dim3((a.out_rows + 4 * R - 1) / (4 * R), nw), 128>>>(a);
}

template <int R>
void exp_rows_al(const kern::MatvecArgs& a, int nw) {
    kern::k_matvec_q8_exp_w32_rows_al<16, R><<<dim3((a.out_rows + 4 * R - 1) / (4 * R), nw), 128>>>(a);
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
    const std::function<void(const kern::MatvecArgs&, int)> v[kExpVariants] = {
        [](const kern::MatvecArgs& a, int nw) {
            kern::k_matvec_q8_exp_w32<16><<<dim3((a.out_rows + 3) / 4, nw), 128>>>(a);
        },
        exp_rows<2>,
        exp_rows<4>,
        exp_rows<8>,
        exp_rows_al<2>,
        exp_rows_al<4>,
        exp_rows_al<8>};
    int fails = 0;
    for (int nb : {1, 8}) {
        kern::MatvecArgs a = c.a;
        a.nb = nb, a.n_used = n_used, a.x_div = per_token ? n_used : 1, a.exp_ids = ids.as<int>();
        const int nw = nb * n_used;
        a.y = c.y_old.as<float>();
        v[0](a, nw);
        for (int i = 1; i < kExpVariants; i++) {
            a.y = c.y_new.as<float>();
            v[i](a, nw);
            cuda_check(cudaDeviceSynchronize(), "experts");
            fails += compare(c, (size_t)nw * rows,
                             "experts " + std::to_string(rows) + "x" + std::to_string(k) + " nb " + std::to_string(nb) +
                                 " variant " + std::to_string(i));
        }
        if (!bench) continue;
        const double gb = (double)a.row_bytes * rows * nw / 1e9;
        std::printf("BENCH experts %dx%d nb %d (GB/s, 1/2/4/8 rows per warp, then 2/4/8 with word loads):", rows, k,
                    nb);
        for (int i = 0; i < kExpVariants; i++) std::printf(" %.0f", gb / time_ms([&] { v[i](a, nw); }, 50) * 1e3);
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

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int fails = check_lut();
    fails += check_dense<40>(18560, 4096, bench);              // Bolt ssm_in
    fails += check_dense<40>(4096, 8192, bench);               // Bolt ssm_out
    fails += check_dense<40>(12288, 4096, bench);              // drafter gate, up
    fails += check_dense<40>(4096, 12288, bench);              // drafter down
    fails += check_dense<40>(1000, 512, bench);                // L = 8, rows not a multiple of 16
    fails += check_dense<40>(8200, 1024, bench);               // 2 tiles per block, last block partial
    fails += check_dense<40>(1000, 1024, bench);               // 4 tiles per block, last block partial
    fails += check_dense<8>(4096, 4096, bench);                // Bolt attention q, o
    fails += check_dense<8>(1024, 4096, bench);                // Bolt latent down
    fails += check_dense<8>(4096, 1024, bench);                // Bolt latent up
    fails += check_dense<8>(131072, 4096, bench);              // LM head
    fails += check_dense<16>(5376, 4096, bench);               // Bolt shared expert up
    fails += check_dense<16>(4096, 5376, bench);               // Bolt shared expert down
    fails += check_dense<30>(4096, 4096, bench);               // drafter q, o (BF16)
    fails += check_dense<30>(256, 4096, bench);                // drafter k, v
    fails += check_dense<30>(1027, 4096, bench);               // rows not a multiple of 4
    fails += check_experts(2048, 1024, 496, 9, true, bench);   // Bolt expert up (input per token)
    fails += check_experts(1024, 2048, 496, 9, false, bench);  // Bolt expert down (input per item)
    std::printf(fails ? "test_cuda_matvec: %d FAILED\n" : "test_cuda_matvec: ok\n", fails);
    return fails ? 1 : 0;
}
