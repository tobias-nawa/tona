// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The page reader's GPU path on Metal (models/mineru/gpu_reader.h): the text model on the GPU, the tower on the CPU
// for now. Nothing is lent: the memory is shared with the CPU, so the reader allocates beside the chat model, and only
// from what is free now (else it stays on the CPU).
#import <Metal/Metal.h>

#include <string>

#include "backends/metal/gpu_in_use.h"
#include "backends/metal/metal.h"
#include "backends/metal/models/mineru/text.h"
#include "backends/metal/pool_check.h"
#include "backends/metal/reader_register.h"
#include "base/env.h"
#include "core/registry.h"

namespace tona::metal {

namespace {

// The working set minus what all programs hold now (ours included) and the desktop's reserve (pool_check.h); 0 or
// less: none
int64_t reader_available() {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 0;
    return usable_bytes(static_cast<int64_t>(dev.recommendedMaxWorkingSetSize), gpu_in_use_bytes());
}

bool reader_probe(std::string& why) {
    if (env::integer("TONA_READER_GPU", 1) == 0) {
        why = "TONA_READER_GPU=0";
        return false;
    }
    return probe(why);
}

tona::mineru::GpuParts build_reader(const tona::mineru::ReaderBuild& b) {
    tona::mineru::GpuParts p;
    p.text = mineru::make_text(b);
    return p;
}

}  // namespace

void add_mineru_reader() {
    backend::registry::add_reader({"metal", reader_probe, build_reader, nullptr, reader_available, /*auto_pick=*/true});
}

}  // namespace tona::metal
