// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A prompt stopped inside a chunk on Metal (models/ministral3/runner.mm by_layer), on the mini Ministral 3 model: at
// every stop question the slot is at a chunk boundary with the state of a prompt that ended there and continues to
// the fresh logits (stop_check.h), and a stop asked inside chunk 2 lands at its start, not at its end.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>

#include "backends/metal/metal.h"
#include "backends/metal/tests/mini_ministral3.h"
#include "backends/metal/tests/stop_check.h"
#include "models/ministral3/ministral3.h"
#include "testing/test_support.h"

namespace {

constexpr int kChunk = 32, kPrompt = 96;  // three chunks (TONA_PREFILL_CHUNK below)

void check_stops() {
    const std::string path = (std::filesystem::temp_directory_path() / "test_ministral3_stop.gguf").string();
    mini_m3::write_mini_ministral3(path);
    {
        const tona::Mistral3Model m(path);
        tona::backend::CreateOptions opts{};
        opts.max_ctx = int64_t{4} * kPrompt;
        auto be = tona::metal::create(m, opts);
        const stop_check::Ref r = stop_check::reference(*be, m.hp().vocab, kChunk, kPrompt);
        const stop_check::Result res = stop_check::check_every_stop(*be, r);
        std::printf("  %d stop questions over %d tokens, %d wrong; a stop inside chunk 2 lands at %d\n", res.asks,
                    kPrompt, res.wrong, res.inside_chunk2);
        EXPECT(res.asks > kPrompt / kChunk);  // questions inside the chunks, not only at their starts
        EXPECT(res.wrong == 0);
        EXPECT(res.inside_chunk2 == kChunk);
    }
    std::filesystem::remove(path);
}

}  // namespace

int main() {
    setenv("TONA_DETERMINISTIC", "1", 1);
    setenv("TONA_SEQS", "1", 1);
    setenv("TONA_PREFILL_CHUNK", std::to_string(kChunk).c_str(), 1);
    tona::metal::register_backend();
    return tona::test::run("ministral3_stop", [] { check_stops(); });
}
