// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Two conversations in the global KV caches of Inkling on HIP (core/memory/resident_slots.h, #1638): the proof of
// testing/inkling_slots_proof.h on the mini Inkling model. Needs the GPU.
// With MODEL.gguf and DRAFTER.gguf after it, it also runs testing/inkling_drafter_proof.h on the real model.
// Usage: test_gpu_inkling_slots MINI.gguf [MODEL.gguf DRAFTER.gguf]
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <exception>

#include "backends/hip/runtime/inkling/backend.h"
#include "gguf/gguf.h"
#include "models/inkling/inkling2_loop.h"
#include "testing/inkling_drafter_proof.h"
#include "testing/inkling_slots_proof.h"

int main(int argc, char** argv) {
    try {
        if (argc < 2) return 2;
        tona::test::set_env("TONA_DETERMINISTIC", "1");
        const tona::Inkling2LoopModel m(argv[1]);
        tona::gpu::inkling::Backend bk(m, 512);
        const auto fill = [](void* p, size_t n) {
            // not zero: a row that comes back wrong must differ
            if (hipMemset(p, 0xA5, n) != hipSuccess || hipDeviceSynchronize() != hipSuccess) std::abort();
        };
        int bad = tona::testing::inkling_slots_proof(bk, m.hp().vocab_real, fill);
        if (argc >= 4) {
            const tona::Inkling2LoopModel big(argv[2]);
            const tona::Gguf dg(argv[3]);
            tona::gpu::inkling::Backend bd(big, 1024, &dg);
            bad += tona::testing::inkling_drafter_proof(bd, big.hp().vocab_real, big.hp().d);
        }
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_gpu_inkling_slots: %s\n", e.what());
        return 1;
    }
}
