// Per-sequence GPU state (DeltaNet live/backup/saved recurrent state + F16 KV cache) and HostSnap stash/unstash.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "backend/backend.h"
#include "backend/cuda/device.h"
#include "backend/cuda/plan.h"
#include "model/qwen35moe.h"

namespace tona::cuda {

struct Recurrent {
    DevBuf blob;  // contiguous [dn_state_0..n_dn-1, dn_conv_0..n_dn-1] for single-call D2D copy
    std::vector<float*> dn_state;
    std::vector<float*> dn_conv;
};

struct SeqState {
    Recurrent live;
    Recurrent backup;
    Recurrent saved;
    std::vector<DevBuf> kv_k;  // per attention layer: [max_ctx, n_head_kv, head_dim] F16
    std::vector<DevBuf> kv_v;
    int64_t pos = 0;
    std::vector<int32_t> tokens;
    bool has_saved = false;
    int64_t snap_pos = 0;
    std::vector<int32_t> snap_tokens;
    int pending_nb = 0;
    int32_t pending_tokens[backend::BMAX] = {};
};

SeqState make_seq(const Qwen35Hparams& h, const SeqLayout& l, int64_t max_ctx, cudaStream_t st);
void clear_seq(SeqState& s, cudaStream_t st);
void copy_recurrent(const Recurrent& from, Recurrent& to, cudaStream_t st);
void stash_seq(const SeqState& s, const SeqLayout& l, backend::HostSnap& out, cudaStream_t st);
void unstash_seq(SeqState& s, const SeqLayout& l, const backend::HostSnap& in, int64_t max_ctx, cudaStream_t st);
bool snap_fits_seq(const SeqLayout& l, const backend::HostSnap& in, int64_t max_ctx);

}  // namespace tona::cuda
