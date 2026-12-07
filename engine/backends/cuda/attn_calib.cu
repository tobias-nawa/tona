// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <vector>

#include "backends/cuda/attn_calib.h"
#include "backends/cuda/device.h"
#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kernels/nh_ops.h"
#include "backends/cuda/kernels/q4_qsa_ops.h"
#include "core/backend.h"

namespace tona::cuda {

namespace {

constexpr int kReps = 20;
constexpr int kBest = 3;
constexpr int kMaxBatch = 8;

}  // namespace

GpuLimits gpu_limits() {
    int dev = 0;
    cuda_check(cudaGetDevice(&dev), "attn calibration device");
    GpuLimits d;
    int clock_khz = 0, bus_bits = 0, l2 = 0;
    cuda_check(cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev), "attn calibration SMs");
    cuda_check(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, dev), "attn calibration memory clock");
    cuda_check(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev), "attn calibration bus");
    cuda_check(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev), "attn calibration L2");
    d.bandwidth_gbs = 2.0 * clock_khz * 1e3 * (bus_bits / 8.0) / 1e9;  // double data rate
    d.l2_mb = l2 >> 20;
    return d;
}

struct AttnBench::Impl {
    AttnKind kind;
    int n_head, n_kv, hd, blk, top_k, max_cells;
    DevBuf q, k, v, part_o, part_ml, out, step, cells, ncells;
    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;

    Impl(AttnKind kd, const AttnShape& s)
        : kind(kd), n_head(s.n_head), n_kv(s.n_kv), hd(s.head_dim), blk(s.blk), top_k(s.top_k), max_cells(s.max_cells) {
        const int max_ctx = s.max_ctx;
        const size_t kv = static_cast<size_t>(max_ctx) * n_kv * hd * sizeof(__half);
        q.alloc(kMaxBatch * static_cast<size_t>(n_head) * hd * sizeof(float));
        k.alloc(kv);
        v.alloc(kv);
        part_o.alloc(kMaxBatch * static_cast<size_t>(n_head) * kern::kAttnSplitsMax * hd * sizeof(float));
        part_ml.alloc(kMaxBatch * static_cast<size_t>(n_head) * kern::kAttnSplitsMax * 2 * sizeof(float));
        out.alloc(q.bytes());
        step.alloc(sizeof(kern::StepParams));
        // 0x3c3c is about 1.06 as a half: finite, so the softmax does real work
        cuda_check(cudaMemset(q.raw(), 0x3c, q.bytes()), "attn calibration fill");
        cuda_check(cudaMemset(k.raw(), 0x3c, kv), "attn calibration fill");
        cuda_check(cudaMemset(v.raw(), 0x3c, kv), "attn calibration fill");
        cuda_check(cudaMemset(part_o.raw(), 0, part_o.bytes()), "attn calibration fill");
        cuda_check(cudaMemset(part_ml.raw(), 0, part_ml.bytes()), "attn calibration fill");
        if (kind == AttnKind::Qsa256) fill_cells(max_ctx);
        cuda_check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "attn calibration stream");
        cuda_check(cudaEventCreate(&e0), "attn calibration event");
        cuda_check(cudaEventCreate(&e1), "attn calibration event");
    }
    ~Impl() {
        if (e0) cudaEventDestroy(e0);
        if (e1) cudaEventDestroy(e1);
        if (st) cudaStreamDestroy(st);
    }

    // A token reads top_k cells spread over the context
    void fill_cells(int max_ctx) {
        const int n_cells = std::min(max_cells, top_k);
        std::vector<int32_t> cells_h(static_cast<size_t>(kMaxBatch) * max_cells), nc(kMaxBatch, n_cells);
        for (size_t i = 0; i < cells_h.size(); ++i) cells_h[i] = static_cast<int32_t>((i * 7) % (max_ctx - 8));
        cells.alloc(cells_h.size() * 4);
        ncells.alloc(nc.size() * 4);
        cuda_check(cudaMemcpy(cells.raw(), cells_h.data(), cells_h.size() * 4, cudaMemcpyHostToDevice),
                   "attn cal cells");
        cuda_check(cudaMemcpy(ncells.raw(), nc.data(), nc.size() * 4, cudaMemcpyHostToDevice), "attn cal cells");
    }

    void launch(int nb, int splits) {
        kern::AttnDecodeArgs a{q.as<float>(),
                               k.as<__half>(),
                               v.as<__half>(),
                               step.as<kern::StepParams>(),
                               part_o.as<float>(),
                               part_ml.as<float>(),
                               out.as<float>(),
                               n_head,
                               n_kv,
                               hd,
                               nb,
                               splits};
        const int thr = (n_head / n_kv) * 32;
        switch (kind) {
            case AttnKind::Dense256:
                kern::launch_gqa_decode(a, st);
                break;
            case AttnKind::Dense128:
                kern::k_gqa_split_128<16><<<dim3(splits, n_kv, nb), thr, 0, st>>>(a);
                kern::k_gqa_combine_128<<<dim3(n_head, nb), 128, 0, st>>>(a);
                break;
            case AttnKind::Qsa256: {
                kern::QsaSparseAttnArgs s{q.as<float>(),
                                          k.as<__half>(),
                                          v.as<__half>(),
                                          cells.as<int32_t>(),
                                          ncells.as<int32_t>(),
                                          step.as<kern::StepParams>(),
                                          part_o.as<float>(),
                                          part_ml.as<float>(),
                                          out.as<float>(),
                                          n_head,
                                          n_kv,
                                          hd,
                                          max_cells,
                                          blk,
                                          top_k,
                                          splits};
                kern::k_qsa_sparse_split_256<256, 16><<<dim3(splits, n_kv, nb), thr, 0, st>>>(s);
                kern::k_gqa_combine_256<<<dim3(n_head, nb), 256, 0, st>>>(a);
                break;
            }
        }
    }
};

AttnBench::AttnBench(AttnKind kind, const AttnShape& shape) : p_(std::make_unique<Impl>(kind, shape)) {}
AttnBench::~AttnBench() = default;

double AttnBench::ms(int ctx, int nb, int splits) {
    Impl& b = *p_;
    kern::StepParams sp{};
    sp.pos = ctx - 8;
    sp.nb = nb;
    cuda_check(cudaMemcpy(b.step.raw(), &sp, sizeof sp, cudaMemcpyHostToDevice), "attn calibration step");
    for (int i = 0; i < 3; ++i) b.launch(nb, splits);
    cuda_check(cudaStreamSynchronize(b.st), "attn calibration warm-up");
    double best = 1e30;
    for (int r = 0; r < kBest; ++r) {
        cuda_check(cudaEventRecord(b.e0, b.st), "attn calibration record");
        for (int i = 0; i < kReps; ++i) b.launch(nb, splits);
        cuda_check(cudaEventRecord(b.e1, b.st), "attn calibration record");
        cuda_check(cudaEventSynchronize(b.e1), "attn calibration sync");
        float t = 0;
        cuda_check(cudaEventElapsedTime(&t, b.e0, b.e1), "attn calibration elapsed");
        best = std::min(best, static_cast<double>(t) / kReps);
    }
    return best;
}

namespace {

// Points of the timing: context and pass width; the kernel is timed on both ends of what the engine runs
struct Point {
    int ctx, nb;
};
constexpr Point kPoints[] = {{2048, 4}, {12288, 1}, {12288, 4}};

std::vector<int> candidates(bool qsa) {
    if (qsa) return {16, 32, 64};
    std::vector<int> c = {32, 64, 128};
    if (gpu_limits().sms > 128) c.push_back(256);
    return c;
}

AttnModel model_of(int n_head, int n_kv, int head_dim) {
    const GpuLimits d = gpu_limits();
    return AttnModel{d.sms, d.bandwidth_gbs, n_head, n_kv, head_dim};
}

bool skip(const char* pin_name, std::atomic<int>& state) {
    return kern::pinned_splits(pin_name) > 0 || backend::deterministic() ||
           env::integer("TONA_CUDA_ATTN_CAL", 1) == 0 || state.load() != 0;
}

// The count of the smallest summed time over the points
SplitCalibration time_candidates(AttnBench& bench, const std::vector<int>& cands, int fallback, const char* what) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<double> score(cands.size(), 0.0);
    for (size_t i = 0; i < cands.size(); ++i)
        for (const Point& p : kPoints) score[i] += bench.ms(p.ctx, p.nb, cands[i]);
    SplitCalibration out;
    out.splits = pick_split(cands.data(), score.data(), static_cast<int>(cands.size()), fallback);
    out.model = fallback;
    out.timed = true;
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "cuda %s attention splits: %d (model %d, calibrated in %.0f ms; summed pass time per count:", what,
                 out.splits, fallback, out.ms);
    for (size_t i = 0; i < cands.size(); ++i) std::fprintf(stderr, " %d: %.1f us", cands[i], score[i] * 1000.0);
    std::fprintf(stderr, ")\n");
    return out;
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
    try {
        AttnBench bench(k256 ? AttnKind::Dense256 : AttnKind::Dense128,
                        AttnShape{n_head, n_kv, head_dim, kPoints[2].ctx + 8});
        const std::vector<int> cands = candidates(false);
        // the model names the count; the timing replaces it only where the measured time is more than 1 % better
        const int model = split_formula(model_of(n_head, n_kv, head_dim), cands.data(), static_cast<int>(cands.size()));
        out = time_candidates(bench, cands, model, k256 ? "Ornith" : "Bolt");
    } catch (const std::exception& e) {
        (void)cudaGetLastError();
        out = SplitCalibration{};
        const std::vector<int> cands = candidates(false);
        out.splits = split_formula(model_of(n_head, n_kv, head_dim), cands.data(), static_cast<int>(cands.size()));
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
    try {
        AttnBench bench(AttnKind::Qsa256, AttnShape{n_head, n_kv, head_dim, kPoints[2].ctx + 8, blk, top_k, max_cells});
        out = time_candidates(bench, candidates(true), kern::kQsaSplitsDefault, "Coder sparse");
    } catch (const std::exception& e) {
        (void)cudaGetLastError();
        out = SplitCalibration{};
        out.splits = kern::kQsaSplitsDefault;
        std::fprintf(stderr, "cuda sparse attention splits: calibration failed (%s), default %d\n", e.what(),
                     out.splits);
    }
    kern::set_calibrated_splits(kern::qsa_splits_state(), out.splits);
    return out;
}

}  // namespace tona::cuda
