// Split count of the decode attention (split-K FlashDecoding), derived from the SM count of the device. Pure host
// code, no CUDA, so the unit tests reach it.
#pragma once

namespace tona::cuda {

// Upper bound of any split count: scratch is sized for the count in use, kernels loop over it
constexpr int kAttnSplitsMax = 256;

// The number of KV-head blocks per SM decides: too few leave SMs idle, too many pay empty splits and a longer combine.
// Placeholder rule until measured; `TONA_CUDA_ATTN_SPLITS` pins a count for A/B runs.
inline int attn_splits_for_sms(int sm_count) {
    (void)sm_count;
    return 128;
}

}  // namespace tona::cuda
