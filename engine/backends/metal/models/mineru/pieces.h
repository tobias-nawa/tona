// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The reader's buffers on Metal: the pieces of the shared list (models/mineru/gpu_pieces.h) in one shared buffer, so
// the text model and the tower take exactly what the plan counts (Objective-C++ only)
#pragma once

#include <exception>
#include <memory>
#include <vector>

#include "backends/metal/device.h"
#include "models/mineru/gpu_pieces.h"

namespace tona::metal::mineru {

using tona::mineru::GpuFailed;
using tona::mineru::PieceMap;
using tona::mineru::ReaderPiece;

inline MTLSize grid1(uint64_t n) { return MTLSizeMake(n, 1, 1); }

// The pieces of the list in one shared buffer; take() gives a piece as a Buf of that buffer
class Pieces {
public:
    Pieces(Device& dev, const std::vector<ReaderPiece>& list) : dev_(dev), list_(list) {
        const int64_t need = pieces_bytes(list_);
        try {
            buf_ = dev_.floats(static_cast<uint64_t>((need + 3) / 4));
        } catch (const std::exception& e) {
            throw GpuFailed(e.what());
        }
        map_ = std::make_unique<PieceMap>(list_, buf_.b.contents, static_cast<int64_t>(buf_.b.length));
    }
    ~Pieces() { dev_.release(buf_); }
    Pieces(const Pieces&) = delete;
    Pieces& operator=(const Pieces&) = delete;
    template <class T>
    Buf take(const char* name, int64_t count) {
        const T* p = map_->take<T>(name, count);
        return buf_.at(
            static_cast<uint64_t>(reinterpret_cast<const uint8_t*>(p) - static_cast<const uint8_t*>(buf_.b.contents)));
    }
    void done() const { map_->done(); }

private:
    Device& dev_;
    std::vector<ReaderPiece> list_;
    Buf buf_;
    std::unique_ptr<PieceMap> map_;
};

// The CPU's view of a piece (the memory is shared)
inline void* host(const Buf& b) { return static_cast<uint8_t*>(b.b.contents) + b.off; }

}  // namespace tona::metal::mineru
