// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// State of one sequence (slot) on the GPU and its copies. The recurrent part (DeltaNet state and conv window, PLE ring)
// exists three times: live, a backup taken before every pass of more than one token (commit(m < nb) restores it and
// replays the DeltaNet recurrence of the m tokens from their kept inputs), and the save point (save_state /
// load_state). The raw indexer keys of the last positions sit in a ring inside the recurrent part: a block's pool row
// needs the keys of its blk positions, and a pass may start up to blk - 1 positions into a block. KV cache and pool
// exist once: rows behind the position are never read, so going back needs no copy of them.
#pragma once
#include <vector>

#include "backends/metal/device.h"
#include "backends/metal/kernels/params.h"
#include "core/backend_types.h"
#include "core/memory/snap_layout.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::metal {

inline uint32_t ple_ring_cap(const Hparams& h) {
    return ple_ring_cap(h.ple_conv, h.ple_ngram, static_cast<uint32_t>(backend::BMAX));
}

// Positions of the raw-key ring: the blk - 1 keys a pass needs from before it, plus the rows a decode pass may write
// and then reject (commit(m < nb), up to BMAX - 1), which must never land on a slot still needed. The same rule as
// HIP's ring ("the last blk, plus one pass", kMegaRawRing in engine/backends/hip/kernels/mega_invariants.h).
inline uint32_t raw_ring_slots(const Hparams& h) { return h.idx_block + static_cast<uint32_t>(backend::BMAX); }

// The recurrent part; start is the next write slot of the PLE ring
struct Recurrent {
    std::vector<Buf> dn_state, dn_win;  // per DeltaNet layer
    Buf ple_ring;                       // [(conv - 1) * ngram + BMAX][streams * d]
    std::vector<Buf> raw_ring;          // per QSA layer [raw_ring_slots][idx dim], slot = position % slots
    uint32_t start = 0;
};

// Inputs of the DeltaNet recurrence of the last decode pass, per DeltaNet layer ([BMAX][ch], [BMAX][v heads] twice):
// what commit(m < nb) replays, so the projections and the rest of the pass need not run again
struct DnKeep {
    std::vector<Buf> qkv, alpha, beta;
};

struct SeqState {
    Recurrent live, backup, saved;
    DnKeep keep;
    std::vector<Buf> kv_k, kv_v;  // per QSA layer [kv_cap + 8][kv heads][head dim], f32 or half
    std::vector<Buf> idx_pool;    // per QSA layer [kv_cap / block + 32][idx dim]
    // The MTP head's QSA layers keep every raw key ([kv_cap][idx dim]): after load_state its valid position may lie
    // behind the save point, further back than a ring reaches
    std::vector<Buf> extra_raw;
    int64_t kv_cap = 0;  // currently allocated KV cells (grows geometrically up to max_ctx)
    bool kv_fp16 = false;
};

// Bytes of the layout, for the sizes of HostSnap and the checks of snap_fits
struct SeqLayout {
    uint64_t recurrent = 0;  // all buffers of one Recurrent (without start), the raw-key rings included
    uint64_t kv = 0;         // bytes of one position in one QSA layer: K (and V)
    uint64_t pool = 0;       // one pooled block in one QSA layer
    uint32_t n_qsa = 0, idx_block = 0;
    uint64_t kv_row() const { return uint64_t{n_qsa} * 2 * kv; }  // one position over all QSA layers
    uint64_t pool_rows(int64_t pos) const { return backend::snap_pool_rows(pos, idx_block); }
};

// extra_qsa: QSA buffers behind those of the layers (the MTP head's), never stashed; kv_fp16: K and V in IEEE half
SeqState make_seq(Device& dev, const Hparams& h, int64_t max_ctx, int extra_qsa, bool kv_fp16);
void release_seq(Device& dev, SeqState& s);
// Grows s's KV + indexer buffers geometrically to hold needed_pos tokens, copying [0..live_pos).
bool ensure_seq_kv(Device& dev, SeqState& s, const Hparams& h, int64_t needed_pos, int64_t max_ctx, int64_t live_pos);
// Grows them to new_cap cells (a step below the geometric one when RAM is short); a failed allocation throws
bool grow_seq_kv(Device& dev, SeqState& s, const Hparams& h, int64_t new_cap, int64_t live_pos);
// Shrinks s's KV + indexer buffers back to the initial step capacity on reset().
bool shrink_seq_kv(Device& dev, SeqState& s, const Hparams& h, int64_t max_ctx);
SeqLayout seq_layout(const Hparams& h, bool kv_fp16);
void clear(SeqState& s);

// GPU copy of the recurrent part (blit), encoded into cb
void copy(id<MTLCommandBuffer> cb, const Recurrent& from, Recurrent& to);
// commit(m < nb) of a pass of nb tokens: the DeltaNet state and conv windows from the backup, and the PLE ring slots
// the tokens m .. nb - 1 wrote; start as after m tokens
void restore_after(id<MTLCommandBuffer> cb, SeqState& s, int m, int nb, uint32_t ring_cap);

// The save point (raw-key rings included) and the first pos rows of K, V and pool into RAM, and back (the caller then
// loads it)
void stash(const SeqState& s, const SeqLayout& l, int64_t pos, backend::HostSnap& out);
// stash() without the K and V rows (state, pool), and one row of one K or V buffer in place (shared memory): the file
// path reads the rows in pieces
void stash_head(const SeqState& s, const SeqLayout& l, int64_t pos, backend::HostSnap& out);
const uint8_t* stash_kv_rows(const SeqState& s, const SeqLayout& l, size_t plane, size_t row0);
void unstash(SeqState& s, const SeqLayout& l, const backend::HostSnap& in);
bool snap_fits(const SeqLayout& l, const backend::HostSnap& in, int64_t max_ctx);

}  // namespace tona::metal
