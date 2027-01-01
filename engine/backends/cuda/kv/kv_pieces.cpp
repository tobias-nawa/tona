// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Row ranges of KV planes between VRAM, pinned host memory and any host buffer (kv_pieces.h).
#include "backends/cuda/kv/kv_pieces.h"

#include <algorithm>
#include <cstring>

#include "backends/cuda/device.h"

namespace tona::cuda {

namespace {

// Two pinned buffers and one event each: the CPU copies one chunk while the copy engine moves the other. One set for
// the process (the engine thread is the only caller; it is never freed so that no CUDA call runs at exit).
class KvStage {
public:
    static KvStage& get() {
        static KvStage* s = new KvStage;
        return *s;
    }
    uint8_t* buf(int i) const { return buf_[i].as<uint8_t>(); }
    cudaEvent_t ev(int i) const { return ev_[i]; }

private:
    KvStage() {
        for (int i = 0; i < 2; ++i) {
            buf_[i].alloc(kStageChunkBytes);
            cuda_check(cudaEventCreateWithFlags(&ev_[i], cudaEventDisableTiming), "kv stage event");
        }
    }
    PinnedBuf buf_[2];
    cudaEvent_t ev_[2] = {};
};

// A run of bytes in VRAM and the host memory it is copied from or to
struct Span {
    uint8_t* dev;
    uint8_t* host;
    size_t bytes;
};

// The part of [row0, row0 + rows) that lies in VRAM, in rows
size_t hot_part(const KvPlane& p, size_t row0, size_t rows) {
    return p.hot_rows <= row0 ? 0 : std::min(rows, p.hot_rows - row0);
}

// The spans of a plane's rows [row0, row0 + rows) in VRAM (hot) and in pinned host memory (cold), with the host side at
// `host`
void add_plane(const KvPlane& p, size_t row0, size_t rows, uint8_t* host, std::vector<Span>& hot,
               std::vector<Span>& cold) {
    const size_t h = hot_part(p, row0, rows);
    if (h > 0) hot.push_back({p.hot + row0 * p.row, host, h * p.row});
    if (h < rows) cold.push_back({p.cold + (row0 + h - p.hot_rows) * p.row, host + h * p.row, (rows - h) * p.row});
}

// Walks the spans as one byte stream and hands out up to `cap` bytes at a time, as pieces of single spans: a staging
// chunk holds the tail of one plane and the head of the next, so the ring never stops at a plane boundary
class Walker {
public:
    explicit Walker(const std::vector<Span>& s) : s_(s) {}
    // f(span, offset in span, length, offset in chunk) for each piece; returns the bytes taken
    template <class F>
    size_t take(size_t cap, F&& f) {
        size_t got = 0;
        while (got < cap && i_ < s_.size()) {
            const size_t len = std::min(cap - got, s_[i_].bytes - off_);
            if (len > 0) f(s_[i_], off_, len, got);
            got += len, off_ += len;
            if (off_ >= s_[i_].bytes) ++i_, off_ = 0;
        }
        return got;
    }

private:
    const std::vector<Span>& s_;
    size_t i_ = 0, off_ = 0;
};

size_t total_bytes(const std::vector<Span>& s) {
    size_t n = 0;
    for (const Span& x : s) n += x.bytes;
    return n;
}

// VRAM to host: chunk c is gathered into buffer c % 2 while the CPU spreads chunk c - 1 from the other buffer
void d2h(const std::vector<Span>& spans, cudaStream_t st) {
    const size_t bytes = total_bytes(spans);
    if (bytes == 0) return;
    KvStage& g = KvStage::get();
    struct Piece {
        uint8_t* host;
        size_t at, len;
    };
    std::vector<Piece> pieces[2];
    Walker w(spans);
    const size_t n = (bytes + kStageChunkBytes - 1) / kStageChunkBytes;
    const auto drain = [&](size_t c) {
        cuda_check(cudaEventSynchronize(g.ev(c % 2)), "kv stage wait");
        for (const Piece& p : pieces[c % 2]) std::memcpy(p.host, g.buf(c % 2) + p.at, p.len);
    };
    for (size_t c = 0; c < n; ++c) {
        pieces[c % 2].clear();
        w.take(kStageChunkBytes, [&](const Span& sp, size_t o, size_t len, size_t at) {
            cuda_check(cudaMemcpyAsync(g.buf(c % 2) + at, sp.dev + o, len, cudaMemcpyDeviceToHost, st), "kv read");
            pieces[c % 2].push_back({sp.host + o, at, len});
        });
        cuda_check(cudaEventRecord(g.ev(c % 2), st), "kv stage record");
        if (c > 0) drain(c - 1);
    }
    drain(n - 1);
}

// Host to VRAM: the CPU fills buffer c % 2 once the copies that last used it are done
void h2d(const std::vector<Span>& spans, cudaStream_t st) {
    const size_t bytes = total_bytes(spans);
    if (bytes == 0) return;
    KvStage& g = KvStage::get();
    Walker w(spans);
    const size_t n = (bytes + kStageChunkBytes - 1) / kStageChunkBytes;
    for (size_t c = 0; c < n; ++c) {
        if (c >= 2) cuda_check(cudaEventSynchronize(g.ev(c % 2)), "kv stage wait");
        w.take(kStageChunkBytes, [&](const Span& sp, size_t o, size_t len, size_t at) {
            std::memcpy(g.buf(c % 2) + at, sp.host + o, len);
            cuda_check(cudaMemcpyAsync(sp.dev + o, g.buf(c % 2) + at, len, cudaMemcpyHostToDevice, st), "kv write");
        });
        cuda_check(cudaEventRecord(g.ev(c % 2), st), "kv stage record");
    }
}

// One copy per span, straight between VRAM and the host buffer; the stream is idle at the end
void direct(const std::vector<Span>& spans, bool to_host, cudaStream_t st) {
    for (const Span& s : spans) {
        if (to_host)
            cuda_check(cudaMemcpyAsync(s.host, s.dev, s.bytes, cudaMemcpyDeviceToHost, st), "kv read");
        else
            cuda_check(cudaMemcpyAsync(s.dev, s.host, s.bytes, cudaMemcpyHostToDevice, st), "kv write");
    }
}

// Rows of the planes between VRAM / pinned host memory and `host`, plane after plane. `to_host` false: the other way,
// where `host` is only read (the callers hold it const).
struct Way {
    bool to_host;
    bool staged;  // through the pinned staging ring; false: one copy per plane straight into the host buffer
};

void copy_planes(const std::vector<KvPlane>& planes, size_t row0, size_t rows, uint8_t* host, Way way,
                 cudaStream_t st) {
    const bool to_host = way.to_host, staged = way.staged;
    std::vector<Span> hot, cold;
    for (const KvPlane& p : planes) {
        add_plane(p, row0, rows, host, hot, cold);
        host += rows * p.row;
    }
    if (to_host) {
        if (staged)
            d2h(hot, st);
        else
            direct(hot, true, st);
        cuda_check(cudaStreamSynchronize(st), "kv read sync");  // the cold rows were written by passes on this stream
        for (const Span& c : cold) std::memcpy(c.host, c.dev, c.bytes);
        return;
    }
    if (staged)
        h2d(hot, st);
    else
        direct(hot, false, st);
    cuda_check(cudaStreamSynchronize(st),
               "kv write sync");  // also: nothing of this slot is in flight for the cold rows
    for (const Span& c : cold) std::memcpy(c.dev, c.host, c.bytes);
}

}  // namespace

void kv_stage_warm() { KvStage::get(); }

const uint8_t* kv_plane_read(const KvPlane& p, size_t row0, size_t rows, uint8_t* dst, cudaStream_t st) {
    copy_planes({p}, row0, rows, dst, {true, true}, st);
    return dst;
}

void kv_plane_write(const KvPlane& p, size_t row0, size_t rows, const uint8_t* src, cudaStream_t st) {
    copy_planes({p}, row0, rows, const_cast<uint8_t*>(src), {false, true}, st);
}

void kv_planes_read(const std::vector<KvPlane>& planes, size_t rows, uint8_t* dst, cudaStream_t st) {
    copy_planes(planes, 0, rows, dst, {true, false}, st);
}

void kv_planes_write(const std::vector<KvPlane>& planes, size_t rows, const uint8_t* src, cudaStream_t st,
                     bool mapped) {
    copy_planes(planes, 0, rows, const_cast<uint8_t*>(src), {false, mapped}, st);
}

}  // namespace tona::cuda
