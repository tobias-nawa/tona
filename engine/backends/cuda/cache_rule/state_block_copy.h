// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The copy of a lent state block (core/memory/state_block.h) between the card and host RAM: the runs the block names
// go to one host vector in order and come back to the same addresses, so pointers and captured graphs stay valid.
#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

#include "backends/cuda/cuda.h"
#include "backends/cuda/device.h"
#include "core/memory/budget.h"
#include "core/memory/host_leave.h"
#include "core/memory/state_block.h"
#include "core/scratch_loan.h"

namespace tona::cuda {

// False when the host has no room for the copy (nothing is changed then); the caller declines the loan
inline bool save_block(const backend::StateBlock& b, const void* dev, const std::vector<backend::RowSpan>& live,
                       std::vector<uint8_t>& host, cudaStream_t st) {
    const size_t need = b.saved_bytes(live);
    if (static_cast<int64_t>(need) > backend::host_room_now(backend::free_ram_bytes()).leave_floor) return false;
    try {
        host.resize(need);
    } catch (const std::bad_alloc&) {
        host = {};
        return false;
    }
    size_t at = 0;
    for (const backend::StateBlock::Run& r : b.runs(live)) {
        cuda_check(cudaMemcpyAsync(host.data() + at, static_cast<const uint8_t*>(dev) + r.offset, r.bytes,
                                   cudaMemcpyDeviceToHost, st),
                   "save state block");
        at += r.bytes;
    }
    cuda_check(cudaStreamSynchronize(st), "save state block sync");
    return true;
}

inline void restore_block(const backend::StateBlock& b, void* dev, const std::vector<backend::RowSpan>& live,
                          std::vector<uint8_t>& host, cudaStream_t st) {
    cuda_check(cudaMemsetAsync(dev, 0, b.bytes(), st), "clear state block");
    size_t at = 0;
    for (const backend::StateBlock::Run& r : b.runs(live)) {
        cuda_check(cudaMemcpyAsync(static_cast<uint8_t*>(dev) + r.offset, host.data() + at, r.bytes,
                                   cudaMemcpyHostToDevice, st),
                   "restore state block");
        at += r.bytes;
    }
    cuda_check(cudaStreamSynchronize(st), "restore state block sync");
    host = {};
}

// One chat from row 0: the rows below `pos`
inline bool save_block(const backend::StateBlock& b, const void* dev, size_t pos, std::vector<uint8_t>& host,
                       cudaStream_t st) {
    return save_block(b, dev, std::vector<backend::RowSpan>{{0, pos}}, host, st);
}
inline void restore_block(const backend::StateBlock& b, void* dev, size_t pos, std::vector<uint8_t>& host,
                          cudaStream_t st) {
    restore_block(b, dev, std::vector<backend::RowSpan>{{0, pos}}, host, st);
}

// The loan of a backend whose chat state lies in one block: `Fw` has kv_block(), kv_block_bytes(),
// save_kv_block(spans, host) and restore_kv_block(spans, host). Between passes only (ScratchLoan); no room in host RAM
// or a request above the block: null, and the caller reads on the CPU.
class BlockLoan {
public:
    template <class Fw>
    void* lend(Fw& fw, backend::ScratchLoan& loan, size_t bytes, std::vector<backend::RowSpan> live) {
        if (bytes == 0 || bytes > fw.kv_block_bytes() || !loan.can_lend()) return nullptr;
        live_ = std::move(live);
        if (!fw.save_kv_block(live_, host_)) return nullptr;
        return loan.lend(bytes, fw.kv_block(), fw.kv_block_bytes(), [] {});
    }
    template <class Fw>
    void give_back(Fw& fw, backend::ScratchLoan& loan) {
        if (!loan.lent()) return;
        fw.restore_kv_block(live_, host_);
        loan.give_back();
    }

private:
    std::vector<backend::RowSpan> live_;  // the rows of every conversation that were saved
    std::vector<uint8_t> host_;           // the block's live rows while it is lent
};

}  // namespace tona::cuda
