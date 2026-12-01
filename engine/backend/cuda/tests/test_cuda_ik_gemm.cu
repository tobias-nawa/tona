// The int8 tensor-core GEMM of the Inkling prefill against a double dot product of the dequantized rows with the
// activations as the GPU quantizes them, for every weight type of the IQ3_S file: dense (all tokens in one tile) and
// grouped by expert (tokens picked by a pair list, an expert slot per task). Random blocks with finite scales. Needs
// the GPU, no model file.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backend/cuda/cublaslt.h"
#include "backend/cuda/device.h"
#include "backend/cuda/kernels/f16_gemm.h"
#include "backend/cuda/kernels/ik_gemm.h"
#include "backend/cuda/kernels/matvec.h"
#include "model/gguf.h"
#include "model/quant.h"

namespace {

using namespace tona::cuda;
std::mt19937 rng(7);

struct TypeInfo {
    uint32_t type;
    const char* name;
    int block_bytes;
    std::vector<int> half_offsets;  // fp16 scale fields of a block
};

const TypeInfo kTypes[] = {
    {8, "Q8_0", 34, {0}},     {12, "Q4_K", 144, {0, 2}}, {13, "Q5_K", 176, {0, 2}}, {14, "Q6_K", 210, {208}},
    {16, "IQ2_XXS", 66, {0}}, {17, "IQ2_XS", 74, {0}},   {18, "IQ3_XXS", 98, {0}},  {19, "IQ1_S", 50, {0}},
    {20, "IQ4_NL", 18, {0}},  {21, "IQ3_S", 110, {0}},   {22, "IQ2_S", 82, {0}},    {23, "IQ4_XS", 136, {0}},
    {42, "Q2_0", 18, {0}},
};

std::vector<uint8_t> random_rows(const TypeInfo& ti, int64_t rows, int k) {
    const int64_t rb = tona::type_row_bytes(ti.type, k);
    std::vector<uint8_t> w((size_t)(rb * rows));
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> d(0.001f, 0.02f);
    for (auto& v : w) v = (uint8_t)byte(rng);
    for (size_t b = 0; b * ti.block_bytes < w.size(); ++b)
        for (int off : ti.half_offsets) {
            const __half h = __float2half(d(rng));
            std::memcpy(&w[b * ti.block_bytes + off], &h, 2);
        }
    return w;
}

template <class T>
DevBuf upload(const std::vector<T>& v) {
    DevBuf b(std::max<size_t>(v.size() * sizeof(T), 4));
    cuda_check(cudaMemcpy(b.raw(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return b;
}

template <class T>
std::vector<T> download(const DevBuf& b, size_t n) {
    std::vector<T> v(n);
    cuda_check(cudaMemcpy(v.data(), b.raw(), n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

double rel_error(float got, const float* row, const float* x, int k) {
    double acc = 0, mag = 0;
    for (int i = 0; i < k; ++i) {
        const double t = (double)row[i] * x[i];
        acc += t, mag += std::fabs(t);
    }
    return std::fabs(got - acc) / (mag + 1e-30);
}

struct Shape {
    int np, per, k, nu;  // pairs, rows per expert, K, pairs per token
    bool grouped;
};

double worst_error(const std::vector<float>& y, const std::vector<float>& wf, const std::vector<float>& xr,
                   const std::vector<int>& ids, const Shape& sh) {
    double worst = 0;
    for (int p = 0; p < sh.np; ++p)
        for (int r = 0; r < sh.per; ++r) {
            const int e = sh.grouped ? ids[(size_t)p] : 0;
            worst = std::max(worst, rel_error(y[(size_t)p * sh.per + r], &wf[((size_t)e * sh.per + r) * sh.k],
                                              &xr[(size_t)(sh.grouped ? p / sh.nu : p) * sh.k], sh.k));
        }
    return worst;
}

// The F16 GEMM: activations rounded to F16, weights scaled to F16 in shared memory (about 1e-3 of the sum of |terms|)
// Normal activations rounded to F16 (xr: the rounded values as floats)
void random_activations(std::vector<__half>& xh, std::vector<float>& xr) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < xh.size(); ++i) xh[i] = __float2half(nd(rng)), xr[i] = __half2float(xh[i]);
}

// One matrix with a task list, the experts grouped, or one matrix with the tiles taken from the token count
enum class Mode { tasks, grouped, by_count, f16_weights, f16_acc16 };

// The reference weights as F16 on the device (the f16_weights mode: the weights the dense wide pass decodes once)
DevBuf upload_half(const std::vector<float>& wf) {
    std::vector<__half> h(wf.size());
    for (size_t i = 0; i < wf.size(); ++i) h[i] = __float2half(wf[i]);
    return upload(h);
}

const char* mode_name(Mode mode) {
    switch (mode) {
        case Mode::grouped:
            return "grouped";
        case Mode::by_count:
            return "dense by token count";
        case Mode::f16_weights:
            return "dense F16 weights, by token count";
        case Mode::f16_acc16:
            return "dense F16 weights, F16 accumulate per 64-wide chunk";
        default:
            return "dense";
    }
}

// The device buffers of one case and the sizes the launch needs
struct HalfCase {
    int tokens, np, per, nu = 3, n_exp = 4;
    DevBuf dw, dxh, dids, dy, dpairs, dtasks, dn, dtask1;
};

// The task list of the mode in a (grouped: the sort of the pairs by expert; by_count and F16 weights: none; else one
// task); returns the grid
template <int BM>
int set_tasks(Mode mode, HalfCase& c, IkGemmArgs& a) {
    if (mode == Mode::grouped) {
        k_ik_group<BM><<<1, 256>>>(c.dids.as<int>(), c.np, c.n_exp, c.dpairs.as<int32_t>(), c.dtasks.as<IkGemmTask>(),
                                   c.dn.as<int>());
        a.pairs = c.dpairs.as<int32_t>(), a.tasks = c.dtasks.as<IkGemmTask>(), a.n_tasks_dev = c.dn.as<int>();
        a.x_div = c.nu;
        return a.n_tasks = c.np / BM + c.n_exp;
    }
    a.x_div = 1;
    if (mode == Mode::by_count || mode == Mode::f16_weights ||
        mode == Mode::f16_acc16) {  // tiles of BM rows from the token count, no task list
        a.dense_n = c.tokens;
        return a.n_tasks = (c.tokens + BM - 1) / BM;
    }
    const IkGemmTask t{0, 0, 0, c.tokens};
    cuda_check(cudaMemcpy(c.dtask1.raw(), &t, sizeof t, cudaMemcpyHostToDevice), "task");
    a.tasks = c.dtask1.as<IkGemmTask>(), a.n_tasks = 1;
    return 1;
}

// The kernel of the mode (the F16-weight kernels for the F16 modes, else the decoding kernel of the type); false: type
// not supported
template <int BM, int BN>
bool launch_half(Mode mode, const TypeInfo& ti, const IkGemmArgs& a, int grid) {
    if (mode == Mode::f16_acc16) {
        if constexpr (BM % 64 == 0) f16_gemm_launch<BM, BN, 2, 4, 4, true>(a, nullptr);
        return true;
    }
    if (mode == Mode::f16_weights) return f16_gemm_launch<BM, BN>(a, nullptr), true;
    return ik_gemm_launch<BM, BN>(ti.type, a, grid, nullptr);
}

template <int BM, int BN = 64>
int check_half(const TypeInfo& ti, const std::vector<uint8_t>& w, const std::vector<float>& wf, int rows, int k,
               Mode mode) {
    const bool grouped = mode == Mode::grouped, f16w = mode == Mode::f16_weights || mode == Mode::f16_acc16;
    HalfCase c;
    c.per = grouped ? rows / c.n_exp : rows, c.tokens = grouped ? 40 : 100;
    c.np = grouped ? c.tokens * c.nu : c.tokens;
    std::vector<__half> xh((size_t)c.tokens * k);
    std::vector<float> xr(xh.size());
    random_activations(xh, xr);
    std::vector<int> ids((size_t)c.np);
    for (int p = 0; p < c.np; ++p) ids[(size_t)p] = grouped ? (p / c.nu + 2 * (p % c.nu)) % c.n_exp : 0;
    c.dw = f16w ? upload_half(wf) : upload(w), c.dxh = upload(xh), c.dids = upload(ids),
    c.dy = DevBuf((size_t)c.np * c.per * 4);
    c.dpairs = DevBuf((size_t)c.np * 4), c.dn = DevBuf(4), c.dtask1 = DevBuf(sizeof(IkGemmTask));
    c.dtasks = DevBuf((size_t)(c.np / BM + c.n_exp + 2) * sizeof(IkGemmTask));
    IkGemmArgs a{};
    a.w = c.dw.as<uint8_t>(), a.xh = c.dxh.as<__half>(), a.y = c.dy.as<float>(), a.k = k, a.out_rows = c.per;
    a.row_bytes = f16w ? (int64_t)k * 2 : tona::type_row_bytes(ti.type, k), a.exp_bytes = a.row_bytes * c.per;
    const int grid = set_tasks<BM>(mode, c, a);
    if (!launch_half<BM, BN>(mode, ti, a, grid)) return 1;
    cuda_check(cudaDeviceSynchronize(), "half gemm");
    const auto y = download<float>(c.dy, (size_t)c.np * c.per);
    const double worst = worst_error(y, wf, xr, ids, {c.np, c.per, k, grouped ? c.nu : 1, grouped});
    std::printf("%s: F16 GEMM %s BM %d BN %d, worst error relative to the sum of |terms| %.2e, %s\n", ti.name,
                mode_name(mode), BM, BN, worst, worst < 3e-3 ? "ok" : "FAILED");
    return worst < 3e-3 ? 0 : 1;
}

}  // namespace

// --bench: the F16 GEMM on the size of the model (512 tokens against 2304 rows of 2304), per weight type
void bench() {
    const int rows = 2304, k = 2304, tokens = 512;
    for (const TypeInfo& ti : kTypes) {
        const auto w = random_rows(ti, rows, k);
        DevBuf dw = upload(w), dx((size_t)tokens * k * 2), dy((size_t)tokens * rows * 4), dt(4 * sizeof(IkGemmTask));
        std::vector<IkGemmTask> tasks;
        for (int m0 = 0; m0 < tokens; m0 += 128) tasks.push_back({0, 0, m0, 128});
        cuda_check(cudaMemcpy(dt.raw(), tasks.data(), tasks.size() * sizeof(IkGemmTask), cudaMemcpyHostToDevice), "t");
        cuda_check(cudaMemset(dx.raw(), 0, dx.bytes()), "x");
        IkGemmArgs a{};
        a.w = dw.as<uint8_t>(), a.xh = dx.as<__half>(), a.tasks = dt.as<IkGemmTask>(), a.y = dy.as<float>();
        a.row_bytes = tona::type_row_bytes(ti.type, k), a.k = k, a.out_rows = rows, a.x_div = 1, a.n_tasks = 4;
        if (!ik_gemm_launch<128>(ti.type, a, 4, nullptr)) continue;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0), cudaEventCreate(&e1);
        cudaEventRecord(e0);
        for (int r = 0; r < 20; ++r) ik_gemm_launch<128>(ti.type, a, 4, nullptr);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        std::printf("%s: %.3f ms per GEMM (%.1f TFLOPS)\n", ti.name, ms / 20,
                    2.0 * tokens * rows * k / (ms / 20 * 1e9));
    }
}

// --bench-f16: the own F16 GEMM on the dense matrices of a wide pass (2,048 tokens, 2,560 columns of K, 8,192 rows),
// per tile shape
template <int BM, int BN, int ST, int MTW, int NTW, bool ACC16 = false>
void bench_f16_tile(const IkGemmArgs& a, int tokens) {
    IkGemmArgs b = a;
    b.n_tasks = (tokens + BM - 1) / BM;
    f16_gemm_launch<BM, BN, ST, MTW, NTW, ACC16>(b, nullptr);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int r = 0; r < 20; ++r) f16_gemm_launch<BM, BN, ST, MTW, NTW, ACC16>(b, nullptr);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("F16 GEMM BM %d BN %d stages %d warp tile %dx%d: %.3f ms (%.1f TFLOPS)\n", BM, BN, ST, MTW * 16,
                NTW * 8, ms / 20, 2.0 * tokens * a.out_rows * a.k / (ms / 20 * 1e9));
}

void bench_f16() {
    const int tokens = 2048, k = 2560, rows = 8192;
    DevBuf dw((size_t)rows * k * 2), dx((size_t)tokens * k * 2), dy((size_t)tokens * rows * 4);
    cuda_check(cudaMemset(dw.raw(), 0, dw.bytes()), "w");
    cuda_check(cudaMemset(dx.raw(), 0, dx.bytes()), "x");
    IkGemmArgs a{};
    a.w = dw.as<uint8_t>(), a.xh = dx.as<__half>(), a.y = dy.as<float>(), a.row_bytes = (int64_t)k * 2;
    a.k = k, a.out_rows = rows, a.x_div = 1, a.dense_n = tokens;
    {  // the call of the library on the same shape, timed from the outside (the A/B of the replacement)
        CublasLt lt;
        if (lt.available()) {
            const GemmShape sh{tokens, rows, k, false, -1, 0};
            lt.gemm_nt(dx.as<__half>(), dw.as<__half>(), dy.as<float>(), sh, nullptr);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0), cudaEventCreate(&e1);
            cudaEventRecord(e0);
            for (int r = 0; r < 20; ++r) lt.gemm_nt(dx.as<__half>(), dw.as<__half>(), dy.as<float>(), sh, nullptr);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("library call, same shape: %.3f ms (%.1f TFLOPS)\n", ms / 20,
                        2.0 * tokens * rows * k / (ms / 20 * 1e9));
        }
    }
    bench_f16_tile<128, 64, 2, 2, 4>(a, tokens);
    bench_f16_tile<128, 128, 2, 4, 8>(a, tokens);
    bench_f16_tile<128, 128, 3, 4, 8>(a, tokens);
    bench_f16_tile<128, 64, 2, 4, 4>(a, tokens);
    bench_f16_tile<256, 64, 2, 4, 4>(a, tokens);
    bench_f16_tile<128, 64, 2, 4, 4, true>(a, tokens);
    bench_f16_tile<128, 64, 2, 2, 4, true>(a, tokens);
    bench_f16_tile<128, 128, 2, 4, 8, true>(a, tokens);
}

// The grouped GEMM on the gate/up experts of the model: 128 experts of 2304 rows, `np` pairs (4096: a pass of 512
// tokens, 16384: one of 2048), per weight type
template <int BM, int BN = 64>
void bench_grouped(const TypeInfo& ti, const DevBuf& dw, const DevBuf& dx, const DevBuf& dids, DevBuf& dy) {
    const int n_exp = 128, rows = 2304, k = 2304, nu = 8, np = (int)(dids.bytes() / 4);
    DevBuf dpairs((size_t)np * 4), dtasks((size_t)(np / 32 + n_exp) * sizeof(IkGemmTask)), dn(4);
    IkGemmArgs a{};
    a.w = dw.as<uint8_t>(), a.xh = dx.as<__half>(), a.pairs = dpairs.as<int32_t>(), a.tasks = dtasks.as<IkGemmTask>();
    a.n_tasks_dev = dn.as<int>(), a.y = dy.as<float>(), a.row_bytes = tona::type_row_bytes(ti.type, k);
    a.exp_bytes = a.row_bytes * rows, a.k = k, a.out_rows = rows, a.x_div = nu, a.n_tasks = np / BM + n_exp;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int r = 0; r < 10; ++r) {
        k_ik_group<BM>
            <<<1, 256>>>(dids.as<int>(), np, n_exp, dpairs.as<int32_t>(), dtasks.as<IkGemmTask>(), dn.as<int>());
        ik_gemm_launch<BM, BN>(ti.type, a, a.n_tasks, nullptr);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("%s: grouped BM %d BN %d %.3f ms (%.1f TFLOPS useful)\n", ti.name, BM, BN, ms / 10,
                2.0 * np * rows * k / (ms / 10 * 1e9));
}

void bench_experts(int np) {
    const int n_exp = 128, rows = 2304, k = 2304;
    std::vector<int> ids((size_t)np);
    std::uniform_int_distribution<int> pick(0, n_exp - 1);
    for (auto& v : ids) v = pick(rng);
    for (const uint32_t t : {8u, 16u}) {
        for (const TypeInfo& ti : kTypes)
            if (ti.type == t) {
                const auto w = random_rows(ti, (int64_t)rows * n_exp, k);
                DevBuf dw = upload(w), dids = upload(ids), dx((size_t)np / 8 * k * 2), dy((size_t)np * rows * 4);
                cuda_check(cudaMemset(dx.raw(), 0, dx.bytes()), "x");
                bench_grouped<32>(ti, dw, dx, dids, dy);
                bench_grouped<64>(ti, dw, dx, dids, dy);
                bench_grouped<64, 128>(ti, dw, dx, dids, dy);
            }
    }
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench-f16") == 0) return bench_f16(), 0;
    if (argc > 1) return bench(), bench_experts(argc > 2 ? std::atoi(argv[2]) : 4096), 0;

    int fails = 0;
    const int rows = 96, k = 1024;
    for (const TypeInfo& ti : kTypes) {
        const auto w = random_rows(ti, rows, k);
        std::vector<float> wf((size_t)rows * k);
        tona::dequantize_rows(ti.type, w.data(), 0, rows, k, wf.data());
        fails +=
            check_half<128>(ti, w, wf, rows, k, Mode::tasks) + check_half<32>(ti, w, wf, rows, k, Mode::grouped) +
            check_half<64>(ti, w, wf, rows, k, Mode::grouped) + check_half<64, 128>(ti, w, wf, rows, k, Mode::grouped) +
            check_half<32>(ti, w, wf, rows, k, Mode::by_count) + check_half<64>(ti, w, wf, rows, k, Mode::by_count) +
            check_half<128>(ti, w, wf, rows, k, Mode::by_count) +
            check_half<32>(ti, w, wf, rows, k, Mode::f16_weights) +
            check_half<64>(ti, w, wf, rows, k, Mode::f16_weights) +
            check_half<128>(ti, w, wf, rows, k, Mode::f16_weights) +
            check_half<128>(ti, w, wf, rows, k, Mode::f16_acc16);
    }
    std::printf(fails ? "test_cuda_ik_gemm: %d FAILED\n" : "test_cuda_ik_gemm: ok\n", fails);
    return fails ? 1 : 0;
}
