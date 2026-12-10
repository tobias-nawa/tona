// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// libFuzzer: v4/v5 prompt-cache checkpoint and shared segment header/layout parser.
// Build and run: scripts/fuzz.sh
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "server/checkpoint_file.h"

namespace {

const std::string& input_path() {
    static const std::string path = [] {
        char tmpl[] = "/tmp/tona-fuzz-ckpt-XXXXXX";
        const int fd = mkstemp(tmpl);
        if (fd < 0) std::abort();
        close(fd);
        std::atexit([] { unlink(input_path().c_str()); });
        return std::string(tmpl);
    }();
    return path;
}

void write_input(const uint8_t* data, size_t size) {
    FILE* f = std::fopen(input_path().c_str(), "wb");
    if (!f) std::abort();
    if (size > 0 && std::fwrite(data, 1, size, f) != size) std::abort();
    std::fclose(f);
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    write_input(data, size);
    uint64_t fp = 0x123456789abcdef0ULL;
    size_t state_bytes = 0;
    if (size >= sizeof(tona::server::DiskHead)) {
        tona::server::DiskHead hd{};
        std::memcpy(&hd, data, sizeof hd);
        fp = hd.fingerprint;
        if (hd.n_state <= 65536) state_bytes = static_cast<size_t>(hd.n_state);
    }
    std::vector<int32_t> tokens;
    bool has_logits = false;
    (void)tona::server::read_checkpoint_tokens(input_path(), fp, tokens, has_logits);

    std::vector<tona::server::SegHash> seg_ids;
    (void)tona::server::read_checkpoint_seg_refs(input_path(), fp, seg_ids);

    std::vector<float> logits;
    tona::backend::HostSnap snap;
    const tona::server::CheckpointExpect want{fp, tokens, 64, state_bytes};
    (void)tona::server::read_checkpoint(input_path(), want, logits, snap);
    return 0;
}
