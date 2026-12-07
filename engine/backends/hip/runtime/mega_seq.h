// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// State of the sequences (slots) the Mega backend serves side by side.
#pragma once

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "backends/hip/runtime/kv_vmm.h"
#include "backends/hip/runtime/mega_rope.h"
#include "backends/hip/runtime/mega_types.h"
#include "core/memory/kv_pool.h"
#include "core/memory/slot_patch.h"
#include "core/memory/vram_reserve.h"
#include "core/spec/mtp_track.h"

namespace tona::gpu {

// Buffer with one copy per slot (state, KV, pool); dev[0] is the one build() made, host[s] the host pointer if it
// lives in pinned RAM (KV with a long context). Slots 1..n_seqs_-1 stay null while Cold.
using SeqBuf = backend::SlotBuf;
using backend::SeqPtrPatch;

// Host state per slot (the active slot's state lives in the usual fields, use_slot swaps)
struct SeqHost {
    std::vector<int32_t> tokens, batch, snap_tokens;
    int64_t pos = 0, snap_pos = 0, fw_pos = 0, fw_row0 = 0;
    backend::MtpTrack mtp{.nb = 1};
    RopeState rope;
    uint8_t* snap = nullptr;
    void *ops = nullptr, *mops = nullptr, *mkops = nullptr;  // programs with the addresses of the slot
    size_t vram_bytes = 0, pin_bytes = 0;                    // storage owned by this slot (s > 0)
    int pending_commit = 0, parity = 0, pass_nb = 1, snap_commit = 0, snap_parity = 0, fw_m = 0;
    bool awaiting_commit = false, snap_valid = false, trunk_ok = false;
};

// Pointer j of op `op` in the program of several sequences points at a per-token buffer: forward_multi sets it to
// the first row of slot `seq` (base + sb0 * row)
struct XPatch {
    uint8_t* base;
    int64_t row;
    int op, j, seq;
};

// The program of several sequences made from a program of one: steps with per-slot state run once per slot
struct SeqExpand {
    const std::vector<MegaOp>& ops;  // source program
    const std::vector<std::string>& labels;
    const std::set<int>& per_slot;  // kinds of the steps that run once per slot
    std::vector<MegaOp>& out;
    std::vector<std::string>& out_labels;
    std::vector<XPatch>& patches;
    std::vector<SeqPtrPatch> (&seq_patches)[MEGA_SMAX];  // canonical per-slot buffer patches in `out`
    float* ppart = nullptr;                              // MTP: partial results of the pick, one set per slot
};

// Sequence-slot data inherited privately by Mega to keep gpu/mega.h concise.
struct MegaSeqData {
    std::vector<SeqBuf> seq_bufs_;
    std::vector<SeqHost> seq_host_;
    std::vector<SeqPtrPatch> sseq_patches_, smseq_patches_, smkseq_patches_;
    std::vector<SeqPtrPatch> xseq_patches_[MEGA_SMAX], xmseq_patches_[MEGA_SMAX];
    std::vector<backend::SlotPtrRef> host_ptr_refs_;
    // Program of several sequences: steps with state per slot (seq); pointers to per-token buffers are set by
    // forward_multi per pass to the first row of the slot (xpatch_)
    std::vector<MegaOp> xops_;
    std::vector<std::string> xlabels_;
    std::vector<XPatch> xpatch_;
    MegaOp* xops_host_ = nullptr;  // pinned
    void* d_xops_ = nullptr;
    // the same for the MTP head (mtp_step_multi); the pick per slot in buffers of its own (mpick_x_ + 4 * slot)
    std::vector<MegaOp> xmops_;
    std::vector<std::string> xmlabels_;
    std::vector<XPatch> xmpatch_;
    MegaOp* xmops_host_ = nullptr;
    void* d_xmops_ = nullptr;
    float *mpick_x_ = nullptr, *mpickx_host_ = nullptr;
    // h for the next MTP step per slot (device): a row of mtp_hout_ or, if a pass of another slot would overwrite it,
    // its copy in mtp_hsave_ + slot * hcd
    const float* mtp_hsrc_[MEGA_SMAX] = {};
    float* mtp_hsave_ = nullptr;
    int64_t fw_row0_ = 0;  // first row of the active slot in the last pass (h of the target for MTP)
    backend::SlotTable slot_table_;
    backend::KvPool kv_pool_;
    backend::AdaptiveVramReserve vram_reserve_;
    KvVmmArena kv_vmm_;
    int64_t kv_step_init_ = backend::kDefaultKvStepInit;
    int n_seqs_ = 1, cur_slot_ = 0;
    bool kv_stepped_ = true;  // TONA_KV_STEPPED=0: allocate full max_ctx RAM KV upfront
    bool lazy_slots_ = true;  // TONA_LAZY_SLOTS: default 1 when kv_stepped_, 0 when TONA_KV_STEPPED=0
    bool last_multi_ = false, multi_pass_ = false;
    bool park_request_ = false;  // set by vram_tick under Work priority, taken by the engine thread between passes
};

}  // namespace tona::gpu
