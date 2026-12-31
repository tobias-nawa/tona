// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The shared default of Backend::snap_layout(): a backend that reports only its planes (stash_plane_bytes) shares the
// rows of the common prefix between its checkpoints exactly as one that describes the same layout itself.
#include <string>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/tests/prompt_cache/synth_snap.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using namespace tona::server;
using namespace tona::server::synth;

namespace {

struct Planes final : tona::backend::StashableBackend {
    std::vector<size_t> stash_plane_bytes() const override { return {64, 32}; }
};

void test_default_layout_follows_the_planes() {
    const tona::backend::StashableBackend opaque;
    EXPECT(!opaque.snap_layout().splittable());  // no planes: every checkpoint keeps a whole copy
    const SnapLayout l = Planes().snap_layout();
    EXPECT(l.kv_plane_bytes == std::vector<size_t>({64, 32}) && l.pool_planes == 0 && l.kv_bytes_per_token() == 96);
}

// Four conversations that share a 1056-token head, in a RAM budget that holds them only when the head is shared
StashStats stash_four(MultiPlaneBackend& be, size_t& reused_total) {
    const tona::test::TempDir dir("snap-layout-default");
    const std::string model_path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    const auto model = tona::load_model(model_path);
    const tona::Tokenizer tok(model->gguf());
    Generator gen(*model, be, nullptr, tok, chat_format(model->chat_family()));
    const auto head = std::vector<int32_t>(1056, 3);
    std::vector<std::vector<int32_t>> prompts(4, head);
    for (int p = 0; p < 4; ++p)
        for (int i = 0; i < 444; ++i) prompts[static_cast<size_t>(p)].push_back(1 + p + (i % 4));
    for (const auto& p : prompts) gen.prefill(p);
    // The mock compares every restored row with the rows it would have written: a wrong join throws
    reused_total = 0;
    for (int p = 0; p < 3; ++p) reused_total += gen.prefill(prompts[static_cast<size_t>(p)]).reused;
    return gen.stash_stats();
}

void test_same_sharing_as_a_backend_that_describes_its_layout() {
    tona::test::set_env("TONA_PROMPT_RAM_GB", "0.00085");
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "0");
    const SnapLayout layout{{64, 64, 64, 64}, 0, 0, 0};  // no indexer pool: the case of the default
    MultiPlaneBackend own(tona::test::lc::VOCAB, 4096, layout, true),
        derived(tona::test::lc::VOCAB, 4096, layout, false);
    size_t reused_own = 0, reused_derived = 0;
    const StashStats a = stash_four(own, reused_own), b = stash_four(derived, reused_derived);
    EXPECT(a.shared_segments >= 1 && a.held_bytes < a.logical_bytes * 60 / 100);
    EXPECT(a.entries == b.entries && a.shared_segments == b.shared_segments && a.held_bytes == b.held_bytes &&
           a.logical_bytes == b.logical_bytes);
    EXPECT(reused_own == reused_derived && reused_derived >= size_t{3} * 1500);
    EXPECT(own.unstash_count() == derived.unstash_count() && derived.unstash_count() >= 3);
}

}  // namespace

int main() {
    return tona::test::run("test_snap_layout_default", [] {
        tona::test::set_env("TONA_TEST_FREE_RAM_GB", "1000");  // fixed: a busy machine must not change the cases
        test_default_layout_follows_the_planes();
        test_same_sharing_as_a_backend_that_describes_its_layout();
    });
}
