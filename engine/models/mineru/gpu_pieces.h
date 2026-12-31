// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One list of the device allocations of the page reader. The plan (how many bytes a placement needs) and the build
// (what the backend takes from its range) read the same list, so they cannot count by two formulas: the build takes
// every piece by name, and a piece that is not in the list, is listed twice, has another size, or is never taken
// throws. Backend-free; each backend's arena is a thin wrapper over PieceMap.
#pragma once

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "models/mineru/gpu_reader.h"

namespace tona::mineru {

struct ReaderPiece {
    std::string name;   // "l3.qkv", "patch_w", "work.x", "kv.k", "stage0.qkv", ...
    int64_t bytes = 0;  // what the builder takes: element size times count
    int64_t align = 256;
};

inline int64_t align_up_piece(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

// Where each piece starts: in list order, every start aligned, the next piece at or after the end of the one before
inline std::vector<int64_t> piece_offsets(const std::vector<ReaderPiece>& pieces) {
    std::vector<int64_t> at;
    int64_t pos = 0;
    for (const ReaderPiece& p : pieces) {
        pos = align_up_piece(pos, p.align);
        at.push_back(pos);
        pos += p.bytes;
    }
    return at;
}

// The bytes a range needs: the end of the last piece (the tail after it is not counted), plus the largest alignment
// the range base may lack
inline int64_t pieces_bytes(const std::vector<ReaderPiece>& pieces) {
    if (pieces.empty()) return 0;
    const std::vector<int64_t> at = piece_offsets(pieces);
    return at.back() + pieces.back().bytes;
}

class PieceMap {
public:
    // base must be aligned to the largest align of the list; cap: the bytes of the range
    PieceMap(const std::vector<ReaderPiece>& pieces, void* base, int64_t cap)
        : pieces_(pieces), at_(piece_offsets(pieces)), base_(static_cast<uint8_t*>(base)) {
        std::set<std::string> seen;
        for (const ReaderPiece& p : pieces_) {
            if (p.name.empty() || !seen.insert(p.name).second)
                throw GpuFailed("reader piece named twice or without a name");
        }
        if (pieces_bytes(pieces_) > cap) throw GpuFailed("the reader pieces need more than the range holds");
        taken_.assign(pieces_.size(), false);
    }

    template <class T>
    T* take(const char* name, int64_t count) {
        for (size_t i = 0; i < pieces_.size(); ++i) {
            if (pieces_[i].name != name) continue;
            if (taken_[i]) throw GpuFailed(std::string("reader piece taken twice: ") + name);
            if (count * static_cast<int64_t>(sizeof(T)) != pieces_[i].bytes)
                throw GpuFailed(std::string("reader piece has another size than listed: ") + name);
            taken_[i] = true;
            return reinterpret_cast<T*>(base_ + at_[i]);
        }
        throw GpuFailed(std::string("reader piece not listed: ") + name);
    }

    // At the end of the build: every listed piece was taken
    void done() const {
        for (size_t i = 0; i < pieces_.size(); ++i)
            if (!taken_[i]) throw GpuFailed("reader piece listed and never taken: " + pieces_[i].name);
    }

private:
    std::vector<ReaderPiece> pieces_;
    std::vector<int64_t> at_;
    uint8_t* base_;
    std::vector<bool> taken_;
};

// Every device allocation of the tower and of the text model (gpu_plan.cpp). The sizes are what the builder takes:
// element size times count. Names: tower "t{i}.*" (resident) or "stage0/1.*" (streamed) for matrices, "t{i}.*" for the
// F32 vectors of every layer, "work.*"; text "x.*", "x{i}.*", "kv.k", "kv.v", "w.*". A text row record is 24 bytes
// and an attention block 16 bytes (the backends check their structs).
std::vector<ReaderPiece> tower_pieces(const ReaderBuild& b);
std::vector<ReaderPiece> text_pieces(const ReaderBuild& b);

}  // namespace tona::mineru
