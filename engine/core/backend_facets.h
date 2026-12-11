// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Optional capability facets inherited by Backend (state/host-snapshot stashing and speculative decoding).
// Callers can narrow via Backend::as_stashable() / Backend::as_speculative() without relying on exceptions.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "core/backend_types.h"

namespace tona::backend {

// Save point in the backend and stashed sequences in RAM (defaults report no state/stash support).
class StashableBackend {
public:
    virtual ~StashableBackend() = default;

    virtual void save_state() {}
    virtual void load_state() { throw std::runtime_error("backend: load_state is not supported"); }
    virtual bool has_state() const { return false; }
    virtual const std::vector<int32_t>& snap_tokens() const {
        static const std::vector<int32_t> empty;
        return empty;
    }
    virtual const std::vector<int32_t>& snap_tokens_of(int) const { return snap_tokens(); }
    virtual void stash(HostSnap&) const { throw std::runtime_error("backend: stash is not supported"); }
    // Bytes stash() will allocate for the current restore point (0 without one); lets the caller decide before the copy
    virtual size_t stash_bytes() const { return 0; }
    virtual void unstash(const HostSnap&) { throw std::runtime_error("backend: unstash is not supported"); }
    virtual bool snap_fits(const HostSnap&) const { return false; }
    virtual SnapLayout snap_layout() const { return {}; }
    virtual size_t state_bytes() const { return 0; }
    virtual size_t dring_bytes() const { return 0; }
    virtual size_t kv_row_bytes() const { return 0; }
};

// DFlash block drafter and MTP head interfaces for speculative decoding (defaults report no drafter/MTP support).
class SpeculativeBackend {
public:
    virtual ~SpeculativeBackend() = default;

    // DFlash drafter: catch up m committed features, draft a block of nb with emb
    virtual void set_draft_anchor(int32_t) {}
    virtual void draft(int, const float*, int) { throw std::runtime_error("backend: DFlash draft is not supported"); }
    virtual const float* draft_logits() const { return nullptr; }
    virtual const float* draft_gate() const { return nullptr; }
    // LiLiCorr drafter outputs (null when unused): post-output_norm hidden states [nb - 1][d] and anchor context
    // g_{pos-1} [d]
    virtual const float* draft_hidden() const { return nullptr; }
    virtual const float* draft_anchor() const { return nullptr; }
    // Optional GPU-evaluated LiLiCorr result: returns true and fills tokens/probs when the backend already scored
    // the lattice on device (avoiding the logits D2H copy). False falls back to CPU ref::DFlash::select_lilicorr.
    virtual bool draft_lilicorr_result(std::vector<int32_t>& tokens, std::vector<float>& probs) const {
        (void)tokens;
        (void)probs;
        return false;
    }

    // MTP head: fill catches up the entries to pos() - 1, with next >= 0 also next (proposal behind it);
    // step: tok behind the last entry; step_multi: one per slot, in one pass
    virtual bool has_mtp() const { return false; }
    virtual const PassCosts* pass_costs() const { return nullptr; }
    virtual MtpPick mtp_fill(int32_t) { throw std::runtime_error("backend: MTP is not supported"); }
    virtual MtpPick mtp_step(int32_t) { throw std::runtime_error("backend: MTP is not supported"); }
    virtual void mtp_step_multi(const int*, const int32_t*, int, MtpPick*) {
        throw std::runtime_error("backend: MTP is not supported");
    }
    virtual void mtp_keep_logits(bool) {}  // proposal logits to the host (sampling)
    virtual const float* mtp_logits() const { return nullptr; }
    virtual size_t mtp_rows() const { return 0; }
    virtual int32_t mtp_token(size_t) const { return -1; }  // token of row r of mtp_logits (< 0: free)
};

}  // namespace tona::backend
