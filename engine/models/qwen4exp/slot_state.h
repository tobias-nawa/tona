// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What one conversation of the Coder holds in HIP Mega besides its KV cache, in bytes: the DeltaNet buffers of its
// linear layers (models/deltanet_hip_state.h), the ring of raw indexer keys of every QSA layer (and of the MTP head's),
// the n-gram history and the MTP head's hidden row. The program allocates from these terms (backends/hip/models/
// qwen4exp), the setup sums them.
#pragma once

#include <cstdint>

#include "models/deltanet_hip_state.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::qwen4exp {

// `bmax`: tokens per pass; `raw_ring`: raw indexer keys kept per QSA layer; `mtp`: the head runs
inline uint64_t hip_slot_state_bytes(const Hparams& h, int bmax, int raw_ring, bool mtp) {
    uint64_t qsa = 0;
    for (uint32_t l = 0; l < h.n_layer; l++) qsa += h.is_qsa(l);
    const uint64_t dn_layers = h.n_layer - qsa;
    const HipDeltaNetFloats dn = hip_deltanet_floats(h.dn_v_heads, h.dn_conv, h.dn_k_dim(), h.dn_v_dim(), bmax);
    const uint64_t ring = static_cast<uint64_t>(raw_ring) * h.idx_dim, hd_all = static_cast<uint64_t>(h.n_hc) * h.d;
    const uint64_t ple = ((h.ple_conv - 1) * static_cast<uint64_t>(h.ple_ngram) + bmax) * hd_all;
    return (dn_layers * dn.total() + (qsa + (mtp ? 1 : 0)) * ring + ple + (mtp ? hd_all : 0)) * sizeof(float);
}

}  // namespace tona::qwen4exp
