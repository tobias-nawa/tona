// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A prompt stopped inside a chunk on Metal (models/nemotron_h/runner.mm by_layer), on the mini Bolt model: at every
// stop question the slot is at a chunk boundary with the recurrent state of a prompt that ended there and continues
// to the fresh logits (stop_check.h), and a stop asked inside chunk 2 lands at its start. Without the copy back of the
// recurrent state the layers that ran before the stop leave it advanced, and the state check fails.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "backends/metal/metal.h"
#include "backends/metal/tests/stop_check.h"
#include "models/nemotron_h/nemotron_h_moe.h"
#include "testing/test_support.h"

namespace {

constexpr int kChunk = 32, kPrompt = 96;  // three chunks (TONA_PREFILL_CHUNK below)

void check_stops(const std::string& path) {
    const tona::NemotronHMoeModel m(path);
    tona::backend::CreateOptions opts{};
    opts.max_ctx = int64_t{4} * kPrompt;
    auto be = tona::metal::create(m, opts);
    const stop_check::Ref r = stop_check::reference(*be, m.hp().vocab, kChunk, kPrompt);
    const stop_check::Result res = stop_check::check_every_stop(*be, r);
    std::printf("  %d stop questions over %d tokens, %d wrong; a stop inside chunk 2 lands at %d\n", res.asks, kPrompt,
                res.wrong, res.inside_chunk2);
    EXPECT(res.asks > kPrompt / kChunk);  // questions inside the chunks, not only at their starts
    EXPECT(res.wrong == 0);
    EXPECT(res.inside_chunk2 == kChunk);
}

}  // namespace

static int run(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_bolt_stop MINI_BOLT.gguf\n");
        return 2;
    }
    setenv("TONA_DETERMINISTIC", "1", 1);
    setenv("TONA_SEQS", "1", 1);
    setenv("TONA_PREFILL_CHUNK", std::to_string(kChunk).c_str(), 1);
    tona::metal::register_backend();
    const std::string path = argv[1];
    return tona::test::run("bolt_stop", [&] { check_stops(path); });
}

int main(int argc, char** argv) {
    return tona::test::guard("bolt_stop", [&] { return run(argc, argv); });
}
