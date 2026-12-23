// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Row ranges of KV planes between VRAM, pinned host memory and any host buffer (kv_pieces.h).
#include <algorithm>
#include <cstring>

#include "backends/cuda/device.h"
#include "backends/cuda/kv_pieces.h"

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

// bytes from device memory to dst: chunk i is copied into buffer i % 2 while chunk i - 1 goes on to dst
void d2h(uint8_t* dst, const uint8_t* dev, size_t bytes, cudaStream_t st) {
    if (bytes == 0) return;
    KvStage& g = KvStage::get();
    const size_t n = (bytes + kStageChunkBytes - 1) / kStageChunkBytes;
    const auto chunk = [&](size_t i) { return std::min(kStageChunkBytes, bytes - i * kStageChunkBytes); };
    const auto drain = [&](size_t i) {
        cuda_check(cudaEventSynchronize(g.ev(i % 2)), "kv stage wait");
        std::memcpy(dst + i * kStageChunkBytes, g.buf(i % 2), chunk(i));
    };
    for (size_t i = 0; i < n; ++i) {
        cuda_check(cudaMemcpyAsync(g.buf(i % 2), dev + i * kStageChunkBytes, chunk(i), cudaMemcpyDeviceToHost, st),
                   "kv read");
        cuda_check(cudaEventRecord(g.ev(i % 2), st), "kv stage record");
        if (i > 0) drain(i - 1);
    }
    drain(n - 1);
}

// bytes from src to device memory: the CPU fills buffer i % 2 once the copy that last used it is done
void h2d(uint8_t* dev, const uint8_t* src, size_t bytes, cudaStream_t st) {
    if (bytes == 0) return;
    KvStage& g = KvStage::get();
    const size_t n = (bytes + kStageChunkBytes - 1) / kStageChunkBytes;
    for (size_t i = 0; i < n; ++i) {
        const size_t len = std::min(kStageChunkBytes, bytes - i * kStageChunkBytes);
        if (i >= 2) cuda_check(cudaEventSynchronize(g.ev(i % 2)), "kv stage wait");
        std::memcpy(g.buf(i % 2), src + i * kStageChunkBytes, len);
        cuda_check(cudaMemcpyAsync(dev + i * kStageChunkBytes, g.buf(i % 2), len, cudaMemcpyHostToDevice, st),
                   "kv write");
        cuda_check(cudaEventRecord(g.ev(i % 2), st), "kv stage record");
    }
    cuda_check(cudaStreamSynchronize(st), "kv write sync");
}

// The part of [row0, row0 + rows) that lies in VRAM, in rows
size_t hot_part(const KvPlane& p, size_t row0, size_t rows) {
    return p.hot_rows <= row0 ? 0 : std::min(rows, p.hot_rows - row0);
}

}  // namespace

const uint8_t* kv_plane_read(const KvPlane& p, size_t row0, size_t rows, uint8_t* dst, cudaStream_t st) {
    const size_t hot = hot_part(p, row0, rows);
    d2h(dst, p.hot + row0 * p.row, hot * p.row, st);
    cuda_check(cudaStreamSynchronize(st), "kv read sync");  // the cold rows were written by passes on this stream
    if (hot < rows) std::memcpy(dst + hot * p.row, p.cold + (row0 + hot - p.hot_rows) * p.row, (rows - hot) * p.row);
    return dst;
}

void kv_plane_write(const KvPlane& p, size_t row0, size_t rows, const uint8_t* src, cudaStream_t st) {
    const size_t hot = hot_part(p, row0, rows);
    h2d(p.hot + row0 * p.row, src, hot * p.row, st);
    if (hot < rows) {  // nothing of this slot is in flight: the stream drained at the last pass
        cuda_check(cudaStreamSynchronize(st), "kv write cold sync");
        std::memcpy(p.cold + (row0 + hot - p.hot_rows) * p.row, src + hot * p.row, (rows - hot) * p.row);
    }
}

void kv_planes_read(const std::vector<KvPlane>& planes, size_t rows, uint8_t* dst, cudaStream_t st) {
    for (const KvPlane& p : planes) {
        kv_plane_read(p, 0, rows, dst, st);
        dst += rows * p.row;
    }
}

void kv_planes_write(const std::vector<KvPlane>& planes, size_t rows, const uint8_t* src, cudaStream_t st) {
    for (const KvPlane& p : planes) {
        kv_plane_write(p, 0, rows, src, st);
        src += rows * p.row;
    }
}

}  // namespace tona::cuda
