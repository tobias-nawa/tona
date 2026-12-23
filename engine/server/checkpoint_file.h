// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Checkpoint files of the prompt cache on the SSD: format, writing, and reading with validation. The generator
// (server/prompt_cache.cpp) decides when to write and what to fetch; this file only knows the bytes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/backend_types.h"
#include "gguf/hasher.h"
#include "server/cache/piece_size.h"
#include "server/cache/prefix_store.h"

namespace tona::server {

constexpr uint32_t DISK_MAGIC = 0x43504549;  // "IEPC": value from before the rename to Tona, kept on purpose (a new one
                                             // would invalidate every disk cache)
constexpr uint32_t DISK_VERSION =
    6;  // raise when the content of a checkpoint changes (3: no forward token, 4: rope_delta, 6: image tags)
constexpr uint32_t DISK_VERSION_SHARED = 7;  // suffix-only checkpoint referencing shared .seg prefix files
constexpr uint32_t SEG_MAGIC = 0x53475049;   // "IPGS": shared KV + pool prefix segment file
constexpr uint32_t SEG_VERSION = 1;
constexpr uint64_t FNV_BASIS = Hasher::BASIS;

uint64_t fnv(uint64_t h, const void* p, size_t n);

struct DiskHead {
    uint32_t magic, version;
    uint64_t fingerprint, ntok;
    int64_t pos;
    int32_t commit, parity;
    int64_t rope_delta;  // M-RoPE: RoPE position minus cache index of the next token (backend/image_rows.h)
    uint64_t n_logits, n_state, n_kv, n_pool, n_dring;
    uint64_t n_image_tags;  // DiskImageTag records at the very end of the file
};

// One image of the cached tokens: where its rows start and its full digest (server/cache/image_tags.h)
struct DiskImageTag {
    uint64_t begin;
    uint32_t rows;
    int32_t px_w, px_h;
    uint32_t reserved;
    uint8_t hash[32];
};

struct DiskV5Ext {
    uint64_t prefix_tokens;
    uint64_t pool_prefix_rows;
    uint64_t total_pool_rows;
    uint64_t pool_row_bytes;
    uint32_t n_segments;
    uint32_t n_kv_planes;
    uint32_t pool_planes;
    uint32_t pool_block;
};

struct DiskSegRef {
    uint64_t hash_lo, hash_hi;
    uint64_t start_tok, end_tok;
    uint64_t pool_start_row, pool_end_row;
};

struct SegHead {
    uint32_t magic, version;
    uint64_t fingerprint;
    uint64_t hash_lo, hash_hi;
    uint64_t start_tok, end_tok;
    uint64_t pool_start_row, pool_end_row;
    uint64_t n_kv, n_pool;
    uint64_t pool_row_bytes;
    uint32_t n_kv_planes, pool_planes, pool_block, reserved;
};

// Name of the file for these tokens and images: <fingerprint>-<hash of the tokens and image digests>.bin in dir
std::string checkpoint_path(const std::string& dir, uint64_t fingerprint, const std::vector<int32_t>& tokens,
                            const std::vector<backend::ImageTag>& images = {});

// Basename of a shared segment file: <fingerprint>-<hash_lo><hash_hi>.seg
std::string segment_filename(uint64_t fingerprint, const SegHash& id);

// Name of a shared segment file in dir (native path separator)
std::string segment_path(const std::string& dir, uint64_t fingerprint, const SegHash& id);

// Writes a self-contained v4 checkpoint to path as a new file with mode 0600; an old file or link under that name
// is removed first and never followed. false if the write failed.
bool write_checkpoint(const std::string& path, uint64_t fingerprint, const std::vector<float>& logits,
                      const backend::HostSnap& snap);

// The KV part of a checkpoint as planes of rows, in file order (HostSnap::kv is the planes one after another). `rows`
// returns the bytes of rows [row0, row0 + rows) of a plane: in `scratch` (room for max(piece_bytes, one row)) or in
// memory that stays valid until the next call. With piece_bytes == 0 every plane is read as one piece and no scratch
// exists (the whole snapshot is the case of one piece per plane).
struct KvPlane {
    size_t row_bytes = 0, rows = 0;
};
using KvRows = std::function<const uint8_t*(size_t plane, size_t row0, size_t rows, uint8_t* scratch)>;
struct KvPieces {
    std::vector<KvPlane> planes;
    KvRows rows;
    size_t piece_bytes = 0;
    PieceLimits
        adaptive;  // pause_s > 0: the piece follows the measured rate (cache/piece_size.h), piece_bytes is ignored
};

// The checkpoint of `head` (everything but head.kv) with its KV read in pieces: the bytes of write_checkpoint, in the
// same order. false if the write or a read failed or `cancel` returned true between two pieces; the caller removes the
// file then.
bool write_checkpoint_pieces(const std::string& path, uint64_t fingerprint, const std::vector<float>& logits,
                             const backend::HostSnap& head, const KvPieces& kv,
                             const std::function<bool()>& cancel = {});

// Writes a shared prefix segment (.seg) with mode 0600 (same symlink-safe NewFile path as write_checkpoint).
bool write_segment_file(const std::string& path, uint64_t fingerprint, const KvSegment& seg,
                        const backend::SnapLayout& layout);

// True if `path` exists and its header and exact file size match `fingerprint`, `seg`, and `layout`.
bool valid_segment_file(const std::string& path, uint64_t fingerprint, const KvSegment& seg,
                        const backend::SnapLayout& layout);

// Reads and validates a shared segment file against `fingerprint`, `ref`, and `layout`.
bool read_segment_file(const std::string& path, uint64_t fingerprint, const DiskSegRef& ref,
                       const backend::SnapLayout& layout, std::shared_ptr<KvSegment>& out);

// Writes a v5 shared-prefix checkpoint referencing `snap.segments` and storing only the suffix KV and pool.
bool write_shared_checkpoint(const std::string& path, uint64_t fingerprint, const std::vector<float>& logits,
                             const SharedSnap& snap, const backend::SnapLayout& layout);

// Whether dir may hold checkpoints: nobody but the owner may be able to write into it (otherwise others could plant
// links or replace files). A directory that is ours and was just created or holds nothing but checkpoint files is set
// to 0700; any other that is writable by group or others is refused, why says in what way.
bool secure_checkpoint_dir(const std::string& dir, bool created, std::string& why);

// Head, tokens and image tags of a file of this model: false for a foreign, outdated or truncated file. has_logits:
// the file holds the logits of its last token (a checkpoint inside a prompt has none).
bool read_checkpoint_tokens(const std::string& path, uint64_t fingerprint, std::vector<int32_t>& tokens,
                            bool& has_logits, std::vector<backend::ImageTag>* images = nullptr);

// Segment ids referenced by a v5 checkpoint file (empty for v4); returns false if the header is foreign or damaged.
bool read_checkpoint_seg_refs(const std::string& path, uint64_t fingerprint, std::vector<SegHash>& out_ids);

// What a file must hold to be accepted
struct CheckpointExpect {
    uint64_t fingerprint;
    const std::vector<int32_t>& tokens;
    size_t vocab;                                            // logits (a file may also hold none)
    size_t state_bytes;                                      // of the backend
    const backend::SnapLayout* layout = nullptr;             // when non-null and splittable, v5 layout must match
    const std::vector<backend::ImageTag>* images = nullptr;  // when non-null, the file's image tags must equal them
};

// Reads a v4 or v5 checkpoint into logits and a complete HostSnap (reconstructing from .seg files for v5).
bool read_checkpoint(const std::string& path, const CheckpointExpect& want, std::vector<float>& logits,
                     backend::HostSnap& snap);

}  // namespace tona::server
