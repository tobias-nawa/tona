// Start calibration of the split count of the decode attention (#136): the engine times its own attention kernel for a
// few counts on private buffers, before the scratch is sized, and takes the fastest. One count per kernel family and
// process, the same for every pass width and context, so the attention output of a position never depends on the width.
#pragma once
#include <cuda_runtime.h>

#include "backend/cuda/split_pick.h"

namespace tona::cuda {

struct SplitCalibration {
    int splits = 0;      // the count in use after the call (the default where nothing was calibrated)
    bool timed = false;  // false: pinned by the environment, TONA_DETERMINISTIC, already decided, or the timing failed
    double ms = 0;       // time the calibration took
};

// Dense GQA decode attention (head dim 256: Ornith; head dim 128: Bolt). Candidates 32, 64, 128 (256 above 128 SMs).
SplitCalibration calibrate_dense_splits(int n_head, int n_kv, int head_dim);

// Sparse-cell attention of the Coder (head dim 256): candidates 16, 32, 64; a token reads `top_k` cells (blocks of
// `blk`), at most `max_cells`
SplitCalibration calibrate_qsa_splits(int n_head, int n_kv, int head_dim, int blk, int top_k, int max_cells);

}  // namespace tona::cuda
