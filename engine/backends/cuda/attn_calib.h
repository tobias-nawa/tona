// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Start calibration of the split count of the decode attention (#136): the engine times its own attention kernel for a
// few counts on private buffers, before the scratch is sized, and takes the fastest. One count per kernel family and
// process, the same for every pass width and context, so the attention output of a position never depends on the width.
#pragma once
#include <cuda_runtime.h>

#include <memory>

#include "backends/cuda/split_pick.h"

namespace tona::cuda {

struct SplitCalibration {
    int splits = 0;      // the count in use after the call (the default where nothing was calibrated)
    bool timed = false;  // false: pinned by the environment, TONA_DETERMINISTIC, already decided, or the timing failed
    double ms = 0;       // time the calibration took
    int model = 0;       // the count the model predicted
};

// Dense GQA decode attention (head dim 256: Ornith; head dim 128: Bolt). Candidates 32, 64, 128 (256 above 128 SMs).
SplitCalibration calibrate_dense_splits(int n_head, int n_kv, int head_dim);

// Sparse-cell attention of the Coder (head dim 256): candidates 16, 32, 64; a token reads `top_k` cells (blocks of
// `blk`), at most `max_cells`
SplitCalibration calibrate_qsa_splits(int n_head, int n_kv, int head_dim, int blk, int top_k, int max_cells);

// The kernels of the families, timed on private buffers: the calibration above and the sweep tool
// (backend/cuda/attn_sweep.cu) use the same launcher, so what is fitted is what runs
enum class AttnKind { Dense256, Dense128, Qsa256 };

struct GpuLimits {
    int sms = 0;
    double bandwidth_gbs = 0;  // peak, from the memory clock and bus width
    int l2_mb = 0;
};
GpuLimits gpu_limits();

struct AttnShape {
    int n_head = 0, n_kv = 1, head_dim = 256;
    int max_ctx = 0;  // longest context the buffers hold
    // the sparse kernel reads `top_k` cells (blocks of `blk`) of at most `max_cells` per token
    int blk = 64, top_k = 2048, max_cells = 2112;
};

class AttnBench {
public:
    AttnBench(AttnKind kind, const AttnShape& shape);
    ~AttnBench();
    AttnBench(const AttnBench&) = delete;
    AttnBench& operator=(const AttnBench&) = delete;
    // ms per pass (kernel and combine), the best of three runs of 20 launches after a warm-up
    double ms(int ctx, int nb, int splits);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace tona::cuda
