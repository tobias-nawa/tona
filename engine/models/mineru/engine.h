// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the generation loop needs from a compute path: the FP32 oracle (oracle_engine.cpp) and the fast path
// (fast_engine.cpp) both implement it, so the loop, the sampler and the prompt are shared and the two paths differ in
// arithmetic only.
#pragma once

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "models/mineru/image_prep.h"
#include "models/mineru/prompt.h"

namespace tona::mineru {

// The shared cache of a batched text model has no room for the rows asked for. The loop reads the group again one
// request at a time, each with the whole cache.
struct KvFull : std::runtime_error {
    KvFull() : std::runtime_error("the shared attention cache of the reader is full") {}
};

// Rows appended to one sequence of a batched forward pass
struct SeqChunk {
    int seq = 0;
    int n = 0;
    const float* emb = nullptr;  // [n, n_embd]
    const Pos3* pos = nullptr;   // [n]
};

class Engine {
public:
    virtual ~Engine() = default;
    // Image features [n_tokens, n_embd]; empty when `cancel` stopped it
    virtual std::vector<float> encode_image(const PreparedImage& img, const std::atomic<bool>* cancel) = 0;
    virtual void reset() = 0;
    virtual void embed(int32_t token, float* out) const = 0;
    // Appends n positions to the sequence and returns the logits of the last one
    virtual const std::vector<float>& forward(const float* emb, int n, const Pos3* pos) = 0;
    virtual int context_length() const = 0;
    virtual size_t n_vocab() const { return 0; }  // logits per row; needed by the batched path only

    // Batched path of a GPU engine: independent sequences with a cache each. An engine without one keeps the defaults
    // (one sequence, the single-sequence functions above), and run_generate_many then reads the requests one by one.
    // Drops the GPU parts after a failure (GpuFailed): everything that follows runs on the CPU path
    virtual void drop_gpu() {}
    // A new page starts: a leased GPU path that moved to the CPU for the last page tries the card again
    virtual void begin_page() {}
    virtual void begin_page(const std::atomic<bool>* /*cancel*/) { begin_page(); }
    // A group of regions is about to be read (`calls_left` groups of the page remain, this one included): a leased GPU
    // path that is on the CPU asks for the card again when that pays; one group is never split between the two
    virtual void begin_region(int /*calls_left*/) {}
    virtual int max_seqs() const { return 1; }
    // Image features of several images, one vector each; empty vectors when `cancel` stopped it
    virtual std::vector<std::vector<float>> encode_images(const std::vector<const PreparedImage*>& imgs,
                                                          const std::atomic<bool>* cancel) {
        std::vector<std::vector<float>> out;
        out.reserve(imgs.size());
        for (const PreparedImage* img : imgs) out.push_back(encode_image(*img, cancel));
        return out;
    }
    // Empties the caches and makes `n` sequences (n <= max_seqs()) ready
    virtual void reset_seqs(int /*n*/) { reset(); }
    // Appends the chunks (at most one per sequence) and returns the logits of the last row of each, in chunk order. The
    // pointers stay valid until the next call.
    virtual std::vector<const float*> forward_seqs(const std::vector<SeqChunk>& chunks) {
        std::vector<const float*> out;
        out.reserve(chunks.size());
        for (const SeqChunk& c : chunks) out.push_back(forward(c.emb, c.n, c.pos).data());
        return out;
    }
};

}  // namespace tona::mineru
