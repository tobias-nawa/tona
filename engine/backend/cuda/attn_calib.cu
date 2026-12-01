#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <vector>

#include "backend/backend.h"
#include "backend/cuda/attn_calib.h"
#include "backend/cuda/device.h"
#include "backend/cuda/kernels/attn.h"
#include "backend/cuda/kernels/nh_ops.h"
#include "backend/cuda/kernels/q4_qsa_ops.h"

namespace tona::cuda {

namespace {

namespace kern = tona::cuda::kern;

// Points of the timing: context and pass width; the kernel is timed on both ends of what the engine runs
struct Point {
    int ctx, nb;
};
constexpr Point kPoints[] = {{2048, 4}, {12288, 1}, {12288, 4}};
constexpr int kReps = 20;
constexpr int kBest = 3;

int sm_count() {
    int dev = 0, n = 0;
    cuda_check(cudaGetDevice(&dev), "attn calibration device");
    cuda_check(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev), "attn calibration SMs");
    return n;
}

// ms per launch, the best of kBest runs of kReps after a warm-up
template <class Launch>
double time_launch(Launch&& launch, cudaStream_t st) {
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cuda_check(cudaEventCreate(&e0), "attn calibration event");
    cuda_check(cudaEventCreate(&e1), "attn calibration event");
    for (int i = 0; i < 3; ++i) launch();
    cuda_check(cudaStreamSynchronize(st), "attn calibration warm-up");
    double best = 1e30;
    for (int r = 0; r < kBest; ++r) {
        cuda_check(cudaEventRecord(e0, st), "attn calibration record");
        for (int i = 0; i < kReps; ++i) launch();
        cuda_check(cudaEventRecord(e1, st), "attn calibration record");
        cuda_check(cudaEventSynchronize(e1), "attn calibration sync");
        float ms = 0;
        cuda_check(cudaEventElapsedTime(&ms, e0, e1), "attn calibration elapsed");
        best = std::min(best, static_cast<double>(ms) / kReps);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return best;
}

// Private buffers of one calibration: q, a KV cache of kPoints' longest context, partial results for the largest count
struct Buffers {
    DevBuf q, k, v, part_o, part_ml, out, step, cells, ncells;
    Buffers(int n_head, int n_kv, int hd, int max_ctx, int max_splits, int max_cells) {
        const size_t kv = static_cast<size_t>(max_ctx) * n_kv * hd * sizeof(__half);
        q.alloc(8ull * n_head * hd * sizeof(float));
        k.alloc(kv);
        v.alloc(kv);
        part_o.alloc(8ull * n_head * max_splits * hd * sizeof(float));
        part_ml.alloc(8ull * n_head * max_splits * 2 * sizeof(float));
        out.alloc(8ull * n_head * hd * sizeof(float));
        step.alloc(sizeof(kern::StepParams));
        if (max_cells > 0) {
            cells.alloc(8ull * max_cells * sizeof(int32_t));
            ncells.alloc(8 * sizeof(int32_t));
        }
        cuda_check(cudaMemset(q.raw(), 0x3c, q.bytes()), "attn calibration fill");
        cuda_check(cudaMemset(k.raw(), 0x3c, kv), "attn calibration fill");
        cuda_check(cudaMemset(v.raw(), 0x3c, kv), "attn calibration fill");
        cuda_check(cudaMemset(part_o.raw(), 0, part_o.bytes()), "attn calibration fill");
        cuda_check(cudaMemset(part_ml.raw(), 0, part_ml.bytes()), "attn calibration fill");
    }
    void set_step(int pos, int nb) {
        kern::StepParams sp{};
        sp.pos = pos;
        sp.nb = nb;
        cuda_check(cudaMemcpy(step.raw(), &sp, sizeof sp, cudaMemcpyHostToDevice), "attn calibration step");
    }
};

// The count of the smallest summed time over the points; `run(splits, point)` launches one decode attention
template <class Run>
SplitCalibration time_candidates(const std::vector<int>& cands, int fallback, cudaStream_t st, const char* what,
                                 Run&& run) {
    SplitCalibration out;
    out.splits = fallback;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<double> score(cands.size(), 0.0);
    for (size_t i = 0; i < cands.size(); ++i)
        for (const Point& p : kPoints) score[i] += time_launch([&] { run(cands[i], p); }, st);
    out.splits = pick_split(cands.data(), score.data(), static_cast<int>(cands.size()), fallback);
    out.timed = true;
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "cuda %s attention splits: %d (calibrated in %.0f ms; summed pass time per count:", what,
                 out.splits, out.ms);
    for (size_t i = 0; i < cands.size(); ++i) std::fprintf(stderr, " %d: %.1f us", cands[i], score[i] * 1000.0);
    std::fprintf(stderr, ")\n");
    return out;
}

std::vector<int> candidates(bool qsa) {
    if (qsa) return {16, 32, 64};
    std::vector<int> c = {32, 64, 128};
    if (sm_count() > 128) c.push_back(256);
    return c;
}

bool skip(const char* pin_name, std::atomic<int>& state) {
    return kern::pinned_splits(pin_name) > 0 || backend::deterministic() ||
           env::integer("TONA_CUDA_ATTN_CAL", 1) == 0 || state.load() != 0;
}

}  // namespace

SplitCalibration calibrate_dense_splits(int n_head, int n_kv, int head_dim) {
    SplitCalibration out;
    const bool k256 = head_dim == 256 && n_head / n_kv <= 32;
    const bool k128 = head_dim == 128 && n_head / n_kv <= 32;
    if (!(k256 || k128) || skip("TONA_CUDA_ATTN_SPLITS", kern::dense_splits_state())) {
        out.splits = kern::attn_splits();
        return out;
    }
    const std::vector<int> cands = candidates(false);
    const int max_splits = cands.back();
    try {
        cudaStream_t st = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "attn calibration stream");
        {
            Buffers b(n_head, n_kv, head_dim, kPoints[2].ctx + 8, max_splits, 0);
            out = time_candidates(
                cands, kern::kAttnSplitsDefault, st, k256 ? "Ornith" : "Bolt", [&](int splits, Point p) {
                    b.set_step(p.ctx - 8, p.nb);
                    kern::AttnDecodeArgs a{b.q.as<float>(),
                                           b.k.as<__half>(),
                                           b.v.as<__half>(),
                                           b.step.as<kern::StepParams>(),
                                           b.part_o.as<float>(),
                                           b.part_ml.as<float>(),
                                           b.out.as<float>(),
                                           n_head,
                                           n_kv,
                                           head_dim,
                                           p.nb,
                                           splits};
                    if (k256) {
                        kern::launch_gqa_decode(a, st);
                    } else {
                        kern::k_gqa_split_128<16><<<dim3(splits, n_kv, p.nb), (n_head / n_kv) * 32, 0, st>>>(a);
                        kern::k_gqa_combine_128<<<dim3(n_head, p.nb), 128, 0, st>>>(a);
                    }
                });
            cuda_check(cudaStreamSynchronize(st), "attn calibration end");
        }
        cudaStreamDestroy(st);
    } catch (const std::exception& e) {
        (void)cudaGetLastError();
        out.splits = std::min(kern::kAttnSplitsDefault, split_formula(sm_count(), n_kv));
        out.timed = false;
        std::fprintf(stderr, "cuda attention splits: calibration failed (%s), formula %d\n", e.what(), out.splits);
    }
    kern::set_calibrated_splits(kern::dense_splits_state(), out.splits);
    return out;
}

SplitCalibration calibrate_qsa_splits(int n_head, int n_kv, int head_dim, int blk, int top_k, int max_cells) {
    SplitCalibration out;
    if (head_dim != 256 || n_head / n_kv > 32 || skip("TONA_CUDA_QSA_SPLITS", kern::qsa_splits_state())) {
        out.splits = kern::qsa_splits();
        return out;
    }
    const std::vector<int> cands = candidates(true);
    const int n_cells = std::min(max_cells, top_k);  // top_k is in cells (k_qsa_sparse_split_256: top_k / blk blocks)
    try {
        cudaStream_t st = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "attn calibration stream");
        {
            Buffers b(n_head, n_kv, head_dim, kPoints[2].ctx + 8, cands.back(), max_cells);
            std::vector<int32_t> cells(8ull * max_cells), nc(8, n_cells);
            for (size_t i = 0; i < cells.size(); ++i) cells[i] = static_cast<int32_t>((i * 7) % (kPoints[2].ctx - 8));
            cuda_check(cudaMemcpy(b.cells.raw(), cells.data(), cells.size() * 4, cudaMemcpyHostToDevice),
                       "attn cal cells");
            cuda_check(cudaMemcpy(b.ncells.raw(), nc.data(), nc.size() * 4, cudaMemcpyHostToDevice), "attn cal cells");
            out = time_candidates(cands, kern::kQsaSplitsDefault, st, "Coder sparse", [&](int splits, Point p) {
                b.set_step(p.ctx - 8, p.nb);
                kern::QsaSparseAttnArgs a{b.q.as<float>(),
                                          b.k.as<__half>(),
                                          b.v.as<__half>(),
                                          b.cells.as<int32_t>(),
                                          b.ncells.as<int32_t>(),
                                          b.step.as<kern::StepParams>(),
                                          b.part_o.as<float>(),
                                          b.part_ml.as<float>(),
                                          b.out.as<float>(),
                                          n_head,
                                          n_kv,
                                          head_dim,
                                          max_cells,
                                          blk,
                                          top_k,
                                          splits};
                kern::k_qsa_sparse_split_256<256, 16><<<dim3(splits, n_kv, p.nb), (n_head / n_kv) * 32, 0, st>>>(a);
                kern::AttnDecodeArgs ca{nullptr,
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        b.part_o.as<float>(),
                                        b.part_ml.as<float>(),
                                        b.out.as<float>(),
                                        n_head,
                                        n_kv,
                                        head_dim,
                                        p.nb,
                                        splits};
                kern::k_gqa_combine_256<<<dim3(n_head, p.nb), 256, 0, st>>>(ca);
            });
            cuda_check(cudaStreamSynchronize(st), "attn calibration end");
        }
        cudaStreamDestroy(st);
    } catch (const std::exception& e) {
        (void)cudaGetLastError();
        out.splits = kern::kQsaSplitsDefault;
        out.timed = false;
        std::fprintf(stderr, "cuda sparse attention splits: calibration failed (%s), default %d\n", e.what(),
                     out.splits);
    }
    kern::set_calibrated_splits(kern::qsa_splits_state(), out.splits);
    return out;
}

}  // namespace tona::cuda
