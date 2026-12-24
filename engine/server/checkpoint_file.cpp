// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/checkpoint_file.h"

#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>

#include "base/stall.h"
#include "server/cache/checkpoint_put.h"
#include "server/cache/checkpoint_tags.h"
#include "server/cache/file_view.h"
#include "server/cache/new_file.h"

namespace tona::server {

namespace {

constexpr uint32_t kMaxPlanesOrSegs = 1024;  // upper bound rejecting malformed headers before allocating
constexpr uint64_t kMaxImageTags = 4096;     // same, for the image records (the request limit is far below)

bool add_u64(uint64_t& acc, uint64_t v) {
    if (v > std::numeric_limits<uint64_t>::max() - acc) return false;
    acc += v;
    return true;
}

bool mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool head_v4_matches(const DiskHead& hd, uint64_t fingerprint) {
    return hd.magic == DISK_MAGIC && hd.version == DISK_VERSION && hd.fingerprint == fingerprint;
}

bool head_v5_matches(const DiskHead& hd, uint64_t fingerprint) {
    return hd.magic == DISK_MAGIC && hd.version == DISK_VERSION_SHARED && hd.fingerprint == fingerprint;
}

bool head_expect_matches(const DiskHead& hd, const CheckpointExpect& want) {
    return hd.ntok == want.tokens.size() && hd.pos >= 0 && static_cast<uint64_t>(hd.pos) == hd.ntok &&
           (hd.n_logits == want.vocab || hd.n_logits == 0) && hd.n_state == want.state_bytes;
}

bool add_payload_size(const DiskHead& hd, uint64_t& out) {
    uint64_t tok_b = 0, log_b = 0;
    if (!mul_u64(hd.ntok, sizeof(int32_t), tok_b) || !mul_u64(hd.n_logits, sizeof(float), log_b)) return false;
    uint64_t img_b = 0;
    if (hd.n_image_tags > kMaxImageTags || !mul_u64(hd.n_image_tags, sizeof(DiskImageTag), img_b)) return false;
    for (const uint64_t p : {tok_b, log_b, hd.n_state, hd.n_kv, hd.n_pool, hd.n_dring, img_b})
        if (!add_u64(out, p)) return false;
    return true;
}

bool expected_v4_size(const DiskHead& hd, uint64_t& out) {
    out = sizeof hd;
    return add_payload_size(hd, out);
}

bool expected_v5_meta_size(const DiskV5Ext& ext, uint64_t& out) {
    if (ext.n_kv_planes == 0 || ext.n_kv_planes > kMaxPlanesOrSegs || ext.n_segments == 0 ||
        ext.n_segments > kMaxPlanesOrSegs)
        return false;
    out = sizeof(DiskHead) + sizeof(DiskV5Ext);
    return add_u64(out, static_cast<uint64_t>(ext.n_kv_planes) * sizeof(uint64_t)) &&
           add_u64(out, static_cast<uint64_t>(ext.n_segments) * sizeof(DiskSegRef));
}

bool expected_v5_size(const DiskHead& hd, const DiskV5Ext& ext, uint64_t& out) {
    return expected_v5_meta_size(ext, out) && add_payload_size(hd, out);
}

bool images_match(const backend::HostSnap& h, const CheckpointExpect& want) {
    return !want.images || h.image_tags == *want.images;
}

bool read_snap_payload(std::ifstream& in, const DiskHead& hd, std::vector<float>& logits, backend::HostSnap& h) {
    h.tokens.resize(hd.ntok), logits.resize(hd.n_logits);
    h.state.resize(hd.n_state), h.kv.resize(hd.n_kv), h.pool.resize(hd.n_pool), h.dring.resize(hd.n_dring);
    h.pos = hd.pos, h.commit = hd.commit, h.parity = hd.parity, h.rope_delta = hd.rope_delta;
    in.read(reinterpret_cast<char*>(h.tokens.data()), static_cast<std::streamsize>(hd.ntok * sizeof(int32_t)));
    in.read(reinterpret_cast<char*>(logits.data()), static_cast<std::streamsize>(hd.n_logits * sizeof(float)));
    for (auto* v : {&h.state, &h.kv, &h.pool, &h.dring})
        in.read(reinterpret_cast<char*>(v->data()), static_cast<std::streamsize>(v->size()));
    return read_image_tags(in, hd.n_image_tags, h.image_tags);
}

bool seg_ids_match(const SegHead& sh, uint64_t fp, const DiskSegRef& ref) {
    const bool hdr = sh.magic == SEG_MAGIC && sh.version == SEG_VERSION && sh.fingerprint == fp;
    const bool id = sh.hash_lo == ref.hash_lo && sh.hash_hi == ref.hash_hi;
    const bool tok = sh.start_tok == ref.start_tok && sh.end_tok == ref.end_tok && sh.end_tok > sh.start_tok;
    const bool pool = sh.pool_start_row == ref.pool_start_row && sh.pool_end_row == ref.pool_end_row &&
                      sh.pool_end_row >= sh.pool_start_row;
    return hdr && id && tok && pool;
}

bool seg_head_matches(const SegHead& sh, uint64_t fp, const DiskSegRef& ref, const backend::SnapLayout& layout) {
    if (!seg_ids_match(sh, fp, ref)) return false;
    const bool lay = sh.n_kv_planes == layout.kv_plane_bytes.size() && sh.pool_planes == layout.pool_planes &&
                     sh.pool_row_bytes == layout.pool_row_bytes && sh.pool_block == layout.pool_block;
    if (!lay) return false;
    uint64_t kv_need = 0, pool_need = 0, pool_rows_all = 0;
    if (!mul_u64(sh.end_tok - sh.start_tok, layout.kv_bytes_per_token(), kv_need) || sh.n_kv != kv_need) return false;
    if (!mul_u64(sh.pool_end_row - sh.pool_start_row, layout.pool_planes, pool_rows_all)) return false;
    return mul_u64(pool_rows_all, layout.pool_row_bytes, pool_need) && sh.n_pool == pool_need;
}

bool seg_planes_match(std::ifstream& in, const backend::SnapLayout& layout) {
    std::vector<uint64_t> planes(layout.kv_plane_bytes.size());
    if (!in.read(reinterpret_cast<char*>(planes.data()),
                 static_cast<std::streamsize>(planes.size() * sizeof(uint64_t))))
        return false;
    for (size_t i = 0; i < planes.size(); ++i)
        if (planes[i] != layout.kv_plane_bytes[i]) return false;
    return true;
}

bool v5_seg_chain_ok(uint64_t fp, const DiskV5Ext& ext, const std::vector<DiskSegRef>& refs,
                     const std::vector<int32_t>& tokens) {
    uint64_t cur_tok = 0, cur_row = 0;
    for (const DiskSegRef& r : refs) {
        const bool tok_ok = r.start_tok == cur_tok && r.end_tok > r.start_tok && r.end_tok <= ext.prefix_tokens;
        const bool row_ok =
            r.pool_start_row == cur_row && r.pool_end_row >= r.pool_start_row && r.pool_end_row <= ext.pool_prefix_rows;
        if (!tok_ok || !row_ok) return false;
        const SegHash want_h = compute_seg_hash(fp, r.start_tok, r.end_tok, tokens.data());
        if (r.hash_lo != want_h.lo || r.hash_hi != want_h.hi) return false;
        cur_tok = r.end_tok, cur_row = r.pool_end_row;
    }
    return cur_tok == ext.prefix_tokens && cur_row == ext.pool_prefix_rows;
}

bool validate_v5_segments(uint64_t fp, const DiskHead& hd, const DiskV5Ext& ext, const std::vector<DiskSegRef>& refs,
                          const std::vector<int32_t>& tokens, const backend::SnapLayout& layout) {
    if (ext.prefix_tokens > hd.ntok || ext.pool_prefix_rows > ext.total_pool_rows) return false;
    if (!v5_seg_chain_ok(fp, ext, refs, tokens)) return false;
    uint64_t tot_kv = 0, suf_kv = 0, tot_pool_rows = 0, tot_pool = 0, suf_pool_rows = 0, suf_pool = 0;
    const uint64_t kv_per_tok = layout.kv_bytes_per_token();
    if (!mul_u64(hd.ntok, kv_per_tok, tot_kv) || tot_kv > std::numeric_limits<size_t>::max()) return false;
    if (!mul_u64(hd.ntok - ext.prefix_tokens, kv_per_tok, suf_kv) || hd.n_kv != suf_kv) return false;
    if (ext.pool_planes == 0) return hd.n_pool == 0;
    if (!mul_u64(ext.total_pool_rows, ext.pool_planes, tot_pool_rows) ||
        !mul_u64(tot_pool_rows, ext.pool_row_bytes, tot_pool) || tot_pool > std::numeric_limits<size_t>::max())
        return false;
    if (!mul_u64(ext.total_pool_rows - ext.pool_prefix_rows, ext.pool_planes, suf_pool_rows)) return false;
    return mul_u64(suf_pool_rows, ext.pool_row_bytes, suf_pool) && hd.n_pool == suf_pool;
}

bool layout_matches(const backend::SnapLayout& a, const backend::SnapLayout& b) {
    return a.kv_plane_bytes == b.kv_plane_bytes && a.pool_planes == b.pool_planes &&
           a.pool_row_bytes == b.pool_row_bytes && a.pool_block == b.pool_block;
}

bool parse_v5_layout(const DiskV5Ext& ext, const std::vector<uint64_t>& planes, backend::SnapLayout& layout) {
    layout.kv_plane_bytes.clear();
    layout.kv_plane_bytes.reserve(planes.size());
    uint64_t kv_sum = 0;
    for (const uint64_t w : planes) {
        if (w == 0 || w > std::numeric_limits<size_t>::max() || !add_u64(kv_sum, w)) return false;
        layout.kv_plane_bytes.push_back(static_cast<size_t>(w));
    }
    if (kv_sum == 0 || kv_sum > std::numeric_limits<size_t>::max()) return false;
    if (ext.pool_row_bytes > std::numeric_limits<size_t>::max()) return false;
    if (ext.pool_planes > 0) {
        uint64_t row_all = 0;
        if (ext.pool_row_bytes == 0 || !mul_u64(ext.pool_planes, ext.pool_row_bytes, row_all) ||
            row_all > std::numeric_limits<size_t>::max())
            return false;
    }
    layout.pool_planes = ext.pool_planes;
    layout.pool_row_bytes = static_cast<size_t>(ext.pool_row_bytes);
    layout.pool_block = ext.pool_block;
    return true;
}

bool load_v5_segments(const std::string& path, uint64_t fp, const std::vector<DiskSegRef>& refs,
                      const backend::SnapLayout& layout, SharedSnap& sh) {
    const std::string dir = std::filesystem::path(path).parent_path().string();
    const std::string seg_dir = dir.empty() ? "." : dir;
    sh.segments.reserve(refs.size());
    for (const DiskSegRef& r : refs) {
        std::shared_ptr<KvSegment> seg;
        if (!read_segment_file(segment_path(seg_dir, fp, {r.hash_lo, r.hash_hi}), fp, r, layout, seg)) return false;
        sh.segments.push_back(std::move(seg));
    }
    return true;
}

bool read_v5_checkpoint(std::ifstream& in, const std::string& path, const DiskHead& hd, const CheckpointExpect& want,
                        std::vector<float>& logits, backend::HostSnap& out) {
    DiskV5Ext ext{};
    uint64_t expect_sz = 0;
    std::error_code ec;
    if (!in.read(reinterpret_cast<char*>(&ext), sizeof ext) || !expected_v5_size(hd, ext, expect_sz)) return false;
    if (std::filesystem::file_size(path, ec) != expect_sz || ec) return false;
    std::vector<uint64_t> planes(ext.n_kv_planes);
    std::vector<DiskSegRef> refs(ext.n_segments);
    in.read(reinterpret_cast<char*>(planes.data()), static_cast<std::streamsize>(planes.size() * sizeof(uint64_t)));
    in.read(reinterpret_cast<char*>(refs.data()), static_cast<std::streamsize>(refs.size() * sizeof(DiskSegRef)));
    backend::SnapLayout layout;
    if (!in || !parse_v5_layout(ext, planes, layout)) return false;
    if (want.layout && want.layout->splittable() && !layout_matches(layout, *want.layout)) return false;
    SharedSnap sh;
    sh.prefix_tokens = static_cast<size_t>(ext.prefix_tokens);
    sh.pool_prefix_rows = static_cast<size_t>(ext.pool_prefix_rows);
    sh.total_pool_rows = static_cast<size_t>(ext.total_pool_rows);
    if (!read_snap_payload(in, hd, logits, sh.local) || sh.local.tokens != want.tokens ||
        !images_match(sh.local, want) ||
        !validate_v5_segments(want.fingerprint, hd, ext, refs, sh.local.tokens, layout))
        return false;
    if (!load_v5_segments(path, want.fingerprint, refs, layout, sh)) return false;
    out = materialize_snap(sh, layout);
    return true;
}

bool open_checked_segment(const std::string& path, uint64_t fingerprint, const DiskSegRef& ref,
                          const backend::SnapLayout& layout, std::ifstream& in, SegHead& sh) {
    in.open(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(&sh), sizeof sh) || !seg_head_matches(sh, fingerprint, ref, layout))
        return false;
    uint64_t expect = sizeof sh;
    if (!add_u64(expect, static_cast<uint64_t>(sh.n_kv_planes) * sizeof(uint64_t)) || !add_u64(expect, sh.n_kv) ||
        !add_u64(expect, sh.n_pool))
        return false;
    std::error_code ec;
    return !ec && std::filesystem::file_size(path, ec) == expect && !ec && seg_planes_match(in, layout);
}

}  // namespace

uint64_t fnv(uint64_t h, const void* p, size_t n) {
    Hasher x(h);
    x.bytes(p, n);
    return x.digest();
}

std::string checkpoint_path(const std::string& dir, uint64_t fingerprint, const std::vector<int32_t>& tokens,
                            const std::vector<backend::ImageTag>& images) {
    // Same tokens with other image digests must not share a file (the ids are only a 30-bit prefix of the digest)
    Hasher hh;
    hh.bytes(tokens.data(), tokens.size() * sizeof(int32_t));
    for (const backend::ImageTag& t : images) {
        const DiskImageTag d = to_disk(t);
        hh.bytes(&d, sizeof d);
    }
    const uint64_t th = hh.digest();
    return std::format("{}/{:016x}-{:016x}.bin", dir, fingerprint, th);
}

std::string segment_filename(uint64_t fingerprint, const SegHash& id) {
    return std::format("{:016x}-{:016x}{:016x}.seg", fingerprint, id.lo, id.hi);
}

std::string segment_path(const std::string& dir, uint64_t fingerprint, const SegHash& id) {
    return (std::filesystem::path(dir) / segment_filename(fingerprint, id)).string();
}

bool write_checkpoint(const std::string& path, uint64_t fingerprint, const std::vector<float>& logits,
                      const backend::HostSnap& h, const std::function<bool()>& cancel) {
    KvPieces whole;  // one plane of bytes: the snapshot's own memory, no copy
    if (!h.kv.empty()) whole.planes = {{h.kv.size(), 1}};
    // A cancel is seen after one piece: the floor rate of a copy (base/stall.h) over kCancelLatencyS
    if (cancel) whole.piece_bytes = static_cast<size_t>(backend::CHUNK_FLOOR_BYTES_PER_S * kCancelLatencyS);
    whole.rows = [&](size_t, size_t row0, size_t, uint8_t*) { return h.kv.data() + row0; };
    return write_checkpoint_pieces(path, fingerprint, logits, h, whole, cancel);
}

bool write_segment_file(const std::string& path, uint64_t fingerprint, const KvSegment& seg,
                        const backend::SnapLayout& layout) {
    if (!layout.splittable() || layout.kv_plane_bytes.size() > kMaxPlanesOrSegs) return false;
    const auto n_planes = static_cast<uint32_t>(layout.kv_plane_bytes.size());
    const auto pool_planes = static_cast<uint32_t>(layout.pool_planes);
    const SegHead sh{SEG_MAGIC,        SEG_VERSION,   fingerprint,       seg.id.lo,
                     seg.id.hi,        seg.start_tok, seg.end_tok,       seg.pool_start_row,
                     seg.pool_end_row, seg.kv.size(), seg.pool.size(),   layout.pool_row_bytes,
                     n_planes,         pool_planes,   layout.pool_block, 0};
    std::vector<uint64_t> planes;
    planes.reserve(layout.kv_plane_bytes.size());
    for (const size_t w : layout.kv_plane_bytes) planes.push_back(w);
    NewFile out(path);
    out.put(&sh, sizeof sh);
    out.put(planes.data(), planes.size() * sizeof(uint64_t));
    out.put(seg.kv.data(), seg.kv.size());
    out.put(seg.pool.data(), seg.pool.size());
    return out.ok();
}

bool valid_segment_file(const std::string& path, uint64_t fingerprint, const KvSegment& seg,
                        const backend::SnapLayout& layout) {
    std::ifstream in;
    SegHead sh{};
    const DiskSegRef ref{seg.id.lo, seg.id.hi, seg.start_tok, seg.end_tok, seg.pool_start_row, seg.pool_end_row};
    return open_checked_segment(path, fingerprint, ref, layout, in, sh);
}

bool read_segment_file(const std::string& path, uint64_t fingerprint, const DiskSegRef& ref,
                       const backend::SnapLayout& layout, std::shared_ptr<KvSegment>& out) {
    std::ifstream in;
    SegHead sh{};
    if (!open_checked_segment(path, fingerprint, ref, layout, in, sh)) return false;
    auto seg = std::make_shared<KvSegment>();
    seg->id = {sh.hash_lo, sh.hash_hi};
    seg->start_tok = static_cast<size_t>(sh.start_tok), seg->end_tok = static_cast<size_t>(sh.end_tok);
    seg->pool_start_row = static_cast<size_t>(sh.pool_start_row),
    seg->pool_end_row = static_cast<size_t>(sh.pool_end_row);
    seg->kv.resize(static_cast<size_t>(sh.n_kv)), seg->pool.resize(static_cast<size_t>(sh.n_pool));
    in.read(reinterpret_cast<char*>(seg->kv.data()), static_cast<std::streamsize>(seg->kv.size()));
    in.read(reinterpret_cast<char*>(seg->pool.data()), static_cast<std::streamsize>(seg->pool.size()));
    if (!in) return false;
    out = std::move(seg);
    return true;
}

bool write_shared_checkpoint(const std::string& path, uint64_t fingerprint, const std::vector<float>& logits,
                             const SharedSnap& snap, const backend::SnapLayout& layout) {
    if (!snap.shared() || !layout.splittable() || snap.segments.size() > kMaxPlanesOrSegs ||
        layout.kv_plane_bytes.size() > kMaxPlanesOrSegs)
        return false;
    const auto& h = snap.local;
    const DiskHead hd{DISK_MAGIC,     DISK_VERSION_SHARED, fingerprint,   h.tokens.size(), h.pos,       h.commit,
                      h.parity,       h.rope_delta,        logits.size(), h.state.size(),  h.kv.size(), h.pool.size(),
                      h.dring.size(), h.image_tags.size()};
    const auto n_segs = static_cast<uint32_t>(snap.segments.size());
    const auto n_planes = static_cast<uint32_t>(layout.kv_plane_bytes.size());
    const auto pool_planes = static_cast<uint32_t>(layout.pool_planes);
    const DiskV5Ext ext{snap.prefix_tokens, snap.pool_prefix_rows, snap.total_pool_rows, layout.pool_row_bytes, n_segs,
                        n_planes,           pool_planes,           layout.pool_block};
    std::vector<uint64_t> planes;
    planes.reserve(layout.kv_plane_bytes.size());
    for (const size_t w : layout.kv_plane_bytes) planes.push_back(w);
    std::vector<DiskSegRef> refs;
    refs.reserve(snap.segments.size());
    for (const auto& s : snap.segments)
        refs.push_back({s->id.lo, s->id.hi, s->start_tok, s->end_tok, s->pool_start_row, s->pool_end_row});
    NewFile out(path);
    out.put(&hd, sizeof hd);
    out.put(&ext, sizeof ext);
    out.put(planes.data(), planes.size() * sizeof(uint64_t));
    out.put(refs.data(), refs.size() * sizeof(DiskSegRef));
    out.put(h.tokens.data(), h.tokens.size() * sizeof(int32_t));
    out.put(logits.data(), logits.size() * sizeof(float));
    for (const auto* v : {&h.state, &h.kv, &h.pool, &h.dring}) out.put(v->data(), v->size());
    put_image_tags(out, h.image_tags);
    return out.ok();
}

bool secure_checkpoint_dir(const std::string& dir, bool created, std::string& why) {
    namespace fs = std::filesystem;
#ifdef _WIN32
    (void)created;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return why = "cannot read the directory", false;
    return true;
#else
    struct stat st{};
    if (::stat(dir.c_str(), &st) != 0) return why = "cannot read the directory", false;
    std::error_code ec;
    bool only_ours = true;
    for (const auto& f : fs::directory_iterator(dir, ec)) {
        const auto ext = f.path().extension();
        only_ours = only_ours && (ext == ".bin" || ext == ".seg" || ext == ".tmp" || ext == ".park");
    }
    if (st.st_uid == ::geteuid() && (created || only_ours)) {
        fs::permissions(dir, fs::perms::owner_all, fs::perm_options::replace, ec);
        if (::stat(dir.c_str(), &st) != 0) return why = "cannot read the directory", false;
    }
    if (st.st_mode & (S_IWGRP | S_IWOTH))
        return why = "writable by others and cannot be restricted to the owner (foreign owner or foreign files in it)",
               false;
    return true;
#endif
}

bool read_checkpoint_tokens(const std::string& path, uint64_t fingerprint, std::vector<int32_t>& tokens,
                            bool& has_logits, std::vector<backend::ImageTag>* images) {
    std::ifstream in(path, std::ios::binary);
    DiskHead hd{};
    if (!in.read(reinterpret_cast<char*>(&hd), sizeof hd)) return false;
    std::error_code ec;
    const uint64_t fsz = std::filesystem::file_size(path, ec);
    if (ec) return false;
    uint64_t tok_off = sizeof hd;
    if (head_v5_matches(hd, fingerprint)) {
        DiskV5Ext ext{};
        if (!in.read(reinterpret_cast<char*>(&ext), sizeof ext) || !expected_v5_meta_size(ext, tok_off)) return false;
        in.seekg(static_cast<std::streamoff>(tok_off));
    } else if (!head_v4_matches(hd, fingerprint)) {
        return false;
    }
    // A damaged head must not make us allocate for tokens the file cannot hold
    if (fsz < tok_off || hd.ntok > (fsz - tok_off) / sizeof(int32_t)) return false;
    tokens.assign(static_cast<size_t>(hd.ntok), 0);
    has_logits = hd.n_logits != 0;
    if (!in.read(reinterpret_cast<char*>(tokens.data()), static_cast<std::streamsize>(hd.ntok * sizeof(int32_t))))
        return false;
    if (!images) return true;
    // The records close the file; the size check of the full read guards the rest, here only their place is needed
    uint64_t tags_b = 0;
    if (hd.n_image_tags > kMaxImageTags || !mul_u64(hd.n_image_tags, sizeof(DiskImageTag), tags_b) || fsz < tags_b)
        return false;
    in.seekg(static_cast<std::streamoff>(fsz - tags_b));
    return read_image_tags(in, hd.n_image_tags, *images);
}

bool read_checkpoint_seg_refs(const std::string& path, uint64_t fingerprint, std::vector<SegHash>& out_ids) {
    out_ids.clear();
    std::ifstream in(path, std::ios::binary);
    DiskHead hd{};
    if (!in.read(reinterpret_cast<char*>(&hd), sizeof hd)) return false;
    if (head_v4_matches(hd, fingerprint)) return true;
    if (!head_v5_matches(hd, fingerprint)) return false;
    DiskV5Ext ext{};
    uint64_t meta_sz = 0;
    std::error_code ec;
    const uint64_t fsz = std::filesystem::file_size(path, ec);
    if (ec || !in.read(reinterpret_cast<char*>(&ext), sizeof ext) || !expected_v5_meta_size(ext, meta_sz) ||
        fsz < meta_sz)
        return false;
    in.seekg(static_cast<std::streamoff>(static_cast<uint64_t>(ext.n_kv_planes) * sizeof(uint64_t)), std::ios::cur);
    std::vector<DiskSegRef> refs(ext.n_segments);
    if (!in.read(reinterpret_cast<char*>(refs.data()), static_cast<std::streamsize>(refs.size() * sizeof(DiskSegRef))))
        return false;
    out_ids.reserve(refs.size());
    for (const DiskSegRef& r : refs) out_ids.push_back({r.hash_lo, r.hash_hi});
    return true;
}

std::shared_ptr<MappedLoad> read_checkpoint_mapped(const std::string& path, const CheckpointExpect& want,
                                                   uint64_t max_owned_bytes, std::string& why) {
    std::ifstream in(path, std::ios::binary);
    DiskHead hd{};
    uint64_t size = 0;
    std::error_code ec;
    if (!in.read(reinterpret_cast<char*>(&hd), sizeof hd) || !head_expect_matches(hd, want))
        return why = "unreadable, or made for another model", nullptr;
    if (head_v5_matches(hd, want.fingerprint)) return why = "it refers to segment files, which are read whole", nullptr;
    if (!head_v4_matches(hd, want.fingerprint) || !expected_v4_size(hd, size) ||
        std::filesystem::file_size(path, ec) != size || ec)
        return why = "damaged or of another version", nullptr;
    const uint64_t owned = hd.owned_bytes();
    if (owned > max_owned_bytes)
        return why = std::format("copied state {} MB, room {} MB", owned >> 20, max_owned_bytes >> 20), nullptr;
    try {
        const auto file = std::make_shared<FileView>(path);
        if (file->size() != size) return nullptr;
        auto out = std::make_shared<MappedLoad>();
        backend::HostSnap& h = out->snap;
        const uint8_t* p = file->data() + sizeof hd;
        const auto take = [&p](void* dst, uint64_t n) { n > 0 && (std::memcpy(dst, p, n), p += n); };
        h.tokens.resize(hd.ntok), out->logits.resize(hd.n_logits), h.state.resize(hd.n_state);
        take(h.tokens.data(), hd.ntok * sizeof(int32_t));
        take(out->logits.data(), hd.n_logits * sizeof(float));
        take(h.state.data(), hd.n_state);
        h.kv_view = p, h.kv_view_bytes = hd.n_kv, h.kv_owner = file, p += hd.n_kv;
        file->will_need(h.kv_view, hd.n_kv);  // read ahead while the caller stashes the running conversation
        out->drop_cache = [file, ptr = h.kv_view, n = hd.n_kv] { file->drop(ptr, n); };
        h.pool.resize(hd.n_pool), h.dring.resize(hd.n_dring);
        take(h.pool.data(), hd.n_pool);
        take(h.dring.data(), hd.n_dring);
        h.pos = hd.pos, h.commit = hd.commit, h.parity = hd.parity, h.rope_delta = hd.rope_delta;
        in.seekg(static_cast<std::streamoff>(p - file->data()));
        if (!read_image_tags(in, hd.n_image_tags, h.image_tags) || h.tokens != want.tokens || !images_match(h, want))
            return nullptr;
        return out;
    } catch (const std::exception&) {
        return nullptr;
    }
}

bool read_checkpoint(const std::string& path, const CheckpointExpect& want, std::vector<float>& logits,
                     backend::HostSnap& h) {
    std::ifstream in(path, std::ios::binary);
    DiskHead hd{};
    if (!in.read(reinterpret_cast<char*>(&hd), sizeof hd) || !head_expect_matches(hd, want)) return false;
    if (head_v5_matches(hd, want.fingerprint)) {
        if (read_v5_checkpoint(in, path, hd, want, logits, h)) return true;
        h = backend::HostSnap{};
        return false;
    }
    if (!head_v4_matches(hd, want.fingerprint)) return false;
    std::error_code ec;
    uint64_t size = 0;
    if (!expected_v4_size(hd, size) || std::filesystem::file_size(path, ec) != size || ec) return false;
    if (read_snap_payload(in, hd, logits, h) && h.tokens == want.tokens && images_match(h, want)) return true;
    h = backend::HostSnap{};  // the vectors are not zero-filled: a short read must not leave stale bytes behind
    return false;
}

}  // namespace tona::server
