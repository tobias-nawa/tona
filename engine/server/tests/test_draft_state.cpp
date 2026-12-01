// The warm-up after the load must leave the draft state of a fresh generator: with TONA_DETERMINISTIC the calibration,
// the probe counter and the block size carry from one request to the next, so what the warm-up leaves behind would
// change the draft widths (and with sampling the draws) of the first real request
#include <memory>
#include <string>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/generator.h"
#include "server/tests/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using tona::test::lc::VOCAB;
using tona::test::preempt::PreemptBackend;

namespace {

void test_discard_running_leaves_a_fresh_draft_state() {
    const tona::test::TempDir dir("draft-state");
    const auto model = tona::load_model(tona::test::lc::write_tiny_bolt(dir, "tiny.gguf"));
    const tona::Tokenizer tok(model->gguf());
    const auto& chat = tona::server::chat_format(model->chat_family());
    PreemptBackend be(1, VOCAB, 128, true);
    tona::server::Generator gen(*model, be, nullptr, tok, chat);
    const auto fresh = gen.draft_state();

    const std::vector<int32_t> prompt = {2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5};
    gen.select_slot(prompt, {});
    gen.prefill(prompt);
    gen.generate(24, [](int32_t) { return true; });
    EXPECT(gen.draft_state() != fresh);  // the run changed what a request carries on (else this test proves nothing)

    gen.discard_running();
    EXPECT(gen.draft_state() == fresh);
}

}  // namespace

int main() {
    tona::test::set_env("TONA_DETERMINISTIC", "1");  // before the first deterministic() call: the value is cached
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "0");
    return tona::test::run("test_draft_state", [] { test_discard_running_leaves_a_fresh_draft_state(); });
}
