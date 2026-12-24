// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Two conversations in the global KV caches of Inkling on HIP (core/memory/resident_slots.h, #1638): the proof of
// testing/inkling_slots_proof.h on the mini Inkling model. Needs the GPU.
// Usage: test_gpu_inkling_slots MINI.gguf
#include <hip/hip_runtime.h>

#include <cstdlib>

#include "backends/hip/runtime/inkling/backend.h"
#include "models/inkling/inkling2_loop.h"
#include "testing/inkling_slots_proof.h"

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    tona::test::set_env("TONA_DETERMINISTIC", "1");
    const tona::Inkling2LoopModel m(argv[1]);
    tona::gpu::inkling::Backend bk(m, 512);
    const auto fill = [](void* p, size_t n) {
        // not zero: a row that comes back wrong must differ
        if (hipMemset(p, 0xA5, n) != hipSuccess || hipDeviceSynchronize() != hipSuccess) std::abort();
    };
    return tona::testing::inkling_slots_proof(bk, m.hp().vocab_real, fill) ? 1 : 0;
}
