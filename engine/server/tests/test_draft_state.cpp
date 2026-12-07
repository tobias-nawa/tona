// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The warm-up after the load must leave the state of a fresh generator: with TONA_DETERMINISTIC the calibration,
// the probe counter and the block size carry from one request to the next, so what the warm-up leaves behind would
// change the draft widths (and with sampling the draws) of the first real request.
#include <memory>
#include <string>

#include "gguf/gguf.h"
#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/generator.h"
#include "server/tests/preempt_fixture.h"
#include "server/warm_up.h"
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
    EXPECT(be.has_state());

    gen.discard_running();
    EXPECT(gen.draft_state() == fresh);
    EXPECT(be.pos() == 0);
    EXPECT(!be.has_state());
    EXPECT(gen.stashed() == 0);
    EXPECT(gen.passes() == 0 && gen.gen_tokens() == 0);
}

void test_warm_up_disabled_and_recovery() {
    const tona::test::TempDir dir("warm-up-clean");
    const auto model = tona::load_model(tona::test::lc::write_tiny_bolt(dir, "tiny.gguf"));
    const tona::Tokenizer tok(model->gguf());
    const auto& chat = tona::server::chat_format(model->chat_family());
    PreemptBackend be(2, VOCAB, 128, true);
    tona::server::Generator gen(*model, be, nullptr, tok, chat);
    const auto fresh = gen.draft_state();

    tona::test::unset_env("TONA_WARMUP");
    EXPECT(tona::server::warm_up(gen, tok, "cuda-sm89") == 0.0);
    // Tiny fixture vocab cannot encode ASCII code: warm_up catches the empty-prompt error and recovers cleanly
    EXPECT(tona::server::warm_up(gen, tok, "hip-gfx1200") == 0.0);
    EXPECT(gen.draft_state() == fresh);
    EXPECT(be.pos() == 0);
    EXPECT(!be.has_state());
    EXPECT(gen.stashed() == 0);
    EXPECT(gen.passes() == 0 && gen.gen_tokens() == 0);
}

void test_warm_up_happy_path_resets_state() {
    const tona::test::TempDir dir("warm-up-happy");
    const auto model = tona::load_model(tona::test::lc::write_tiny_bolt(dir, "tiny.gguf"));
    std::vector<std::string> toks;
    std::vector<int32_t> types;
    for (uint32_t i = 0; i < VOCAB; i++) {
        toks.push_back(i == 11 ? "<eos>" : std::string(1, static_cast<char>('a' + i)));
        types.push_back(i == 11 ? 3 : 1);
    }
    tona::test::GgufWriter w;
    w.header(0, 7);
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "qwen35");
    w.kv_arr_str("tokenizer.ggml.tokens", toks);
    w.kv_arr_i32("tokenizer.ggml.token_type", types);
    w.kv_arr_str("tokenizer.ggml.merges", {});
    w.kv_u32("tokenizer.ggml.eos_token_id", 11);
    w.kv_str("general.architecture", "test");
    const auto tok_path = dir.path() / "tok.gguf";
    w.save(tok_path);
    const tona::Gguf tok_file(tok_path.string());
    const tona::Tokenizer tok(tok_file);
    const auto& chat = tona::server::chat_format(model->chat_family());
    PreemptBackend be(2, VOCAB, 128, true);
    tona::server::Generator gen(*model, be, nullptr, tok, chat);
    const auto fresh = gen.draft_state();

    tona::test::unset_env("TONA_WARMUP");
    EXPECT(tona::server::warm_up(gen, tok, "hip-gfx1200") > 0.0);
    EXPECT(gen.draft_state() == fresh);
    EXPECT(be.pos() == 0);
    EXPECT(!be.has_state());
    EXPECT(gen.stashed() == 0);
    EXPECT(gen.passes() == 0 && gen.gen_tokens() == 0);
}

}  // namespace

int main() {
    tona::test::set_env("TONA_DETERMINISTIC", "1");  // before the first deterministic() call: the value is cached
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "0");
    return tona::test::run("test_draft_state", [] {
        test_discard_running_leaves_a_fresh_draft_state();
        test_warm_up_disabled_and_recovery();
        test_warm_up_happy_path_resets_state();
    });
}
