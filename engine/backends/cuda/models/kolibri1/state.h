// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-sequence GPU state for Kolibri 1.1 on CUDA: 40 sliding f16 rings, 4 NVFP4 KV caches + raw K0 + block summaries.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kv/kv_plane_widths.h"
#include "backends/cuda/models/kolibri1/plan.h"
#include "core/backend_types.h"

namespace tona::cuda::kolibri {

struct KolibriSeqState {
    DevBuf state_live;   // contiguous: n_window sliding rings + n_kv_own raw_k0 + n_kv_own blk_sum
    DevBuf state_saved;  // snapshot copy for save_state / load_state
    DevBuf kv_buf;       // [n_kv_own][max_ctx][2][nkv][72] NVFP4 KV cache

    // Per-layer non-owning pointers into state_live and kv_buf (sharing layers point to kv_source[l])
    std::vector<__half*> ring;
    std::vector<uint8_t*> kv;
    std::vector<uint8_t*> blk_sum;
    std::vector<float*> raw_k0;
    std::vector<uint32_t> own_layers;  // the 4 KV-owning layer indices

    int64_t pos = 0;
    int64_t max_ctx = 0;
    int64_t kv_cap =
        0;  // positions per layer that kv_buf holds; grows in steps up to max_ctx (core/memory/kv_dynamic.h)
    std::vector<int32_t> tokens;
    std::vector<int32_t> pending;

    bool has_saved = false;
    int64_t snap_pos = 0;
    std::vector<int32_t> snap_tokens;

    void bind_kv(const Kolibri1Hparams& h, const KolibriSeqLayout& sl);
    size_t alloc(const Kolibri1Hparams& h, const KolibriSeqLayout& sl, int64_t ctx, cudaStream_t st);
    void reset(cudaStream_t st);
    // kv_buf holds `needed_pos` positions per layer: true when it was reallocated (graphs that hold the pointers are
    // stale). A failed allocation leaves the old buffer in place.
    bool ensure_kv(const Kolibri1Hparams& h, const KolibriSeqLayout& sl, int64_t needed_pos, cudaStream_t st);
    bool shrink_kv(const Kolibri1Hparams& h, const KolibriSeqLayout& sl);  // back to the first step
    void save_state(cudaStream_t st);
    void load_state(cudaStream_t st);
    std::vector<KvPlane> kv_planes(const KolibriSeqLayout& sl) const;
    void stash_head(backend::HostSnap& out, cudaStream_t st) const;
    void stash(const KolibriSeqLayout& sl, backend::HostSnap& out, cudaStream_t st) const;
    size_t stash_bytes(const KolibriSeqLayout& sl) const;
    void unstash(const KolibriSeqLayout& sl, const backend::HostSnap& in, cudaStream_t st);
    bool snap_fits(const KolibriSeqLayout& sl, const backend::HostSnap& in) const;
};

}  // namespace tona::cuda::kolibri
