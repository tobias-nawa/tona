// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Two conversations in the global KV caches of Inkling on CUDA (core/memory/resident_slots.h, #1638): the proof of
// testing/inkling_slots_proof.h on the mini Inkling model. Needs the GPU and the model file the fixture writes.
// With MODEL.gguf and DRAFTER.gguf after it, it also runs testing/inkling_drafter_proof.h on the real model.
// Usage: test_cuda_inkling_slots MINI.gguf [MODEL.gguf DRAFTER.gguf]
#include <cstdlib>

#include "backends/cuda/cuda.h"
#include "core/options.h"
#include "gguf/gguf.h"
#include "models/inkling/inkling2_loop.h"
#include "testing/inkling_drafter_proof.h"
#include "testing/inkling_slots_proof.h"

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    tona::test::set_env("TONA_DETERMINISTIC", "1");
    const tona::Inkling2LoopModel m(argv[1]);
    tona::backend::CreateOptions o;
    o.max_ctx = 512;
    auto bk = tona::cuda::create(m, o);
    int bad = tona::testing::inkling_slots_proof(*bk, m.hp().vocab_real);
    if (argc >= 4) {
        const tona::Inkling2LoopModel big(argv[2]);
        const tona::Gguf dg(argv[3]);
        tona::backend::CreateOptions od;
        od.max_ctx = 1024, od.drafter = &dg;
        auto bd = tona::cuda::create(big, od);
        bad += tona::testing::inkling_drafter_proof(*bd, big.hp().vocab_real, big.hp().d);
    }
    return bad ? 1 : 0;
}
