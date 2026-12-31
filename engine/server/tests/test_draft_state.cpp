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
#include "models/nemotron_h/dflash.h"
#include "server/cache/warm_up.h"
#include "server/generator.h"
#include "server/scheduler/prefill_interleave.h"
#include "server/tests/scheduler/preempt_fixture.h"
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
    EXPECT(tona::server::warm_up(gen, tok, false) == 0.0);
    // Tiny fixture vocab cannot encode ASCII code: warm_up catches the empty-prompt error and recovers cleanly
    EXPECT(tona::server::warm_up(gen, tok, true) == 0.0);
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
    EXPECT(tona::server::warm_up(gen, tok, true) > 0.0);
    EXPECT(gen.draft_state() == fresh);
    EXPECT(be.pos() == 0);
    EXPECT(!be.has_state());
    EXPECT(gen.stashed() == 0);
    EXPECT(gen.passes() == 0 && gen.gen_tokens() == 0);
}

class MultiSlotDFlashBackend final : public PreemptBackend {
public:
    struct DraftCall {
        int slot;
        int m;
        bool has_emb;
        int nb;
    };

    MultiSlotDFlashBackend() : PreemptBackend(2, VOCAB, 128, false) {}

    std::vector<DraftCall> draft_calls;
    std::vector<int32_t> draft_toks = {7, 7, 7};
    std::vector<float> draft_probs = {0.99f, 0.99f, 0.99f};

    void draft(int m, const float* emb, int nb) override { draft_calls.push_back({slot(), m, emb != nullptr, nb}); }

    bool draft_lilicorr_result(std::vector<int32_t>& tokens, std::vector<float>& probs) const override {
        tokens = draft_toks;
        probs = draft_probs;
        return true;
    }
};

void test_pending_is_per_slot() {
    const tona::test::TempDir dir("draft-pending-slot");
    const auto model = tona::load_model(tona::test::lc::write_tiny_bolt(dir, "tiny.gguf"));
    tona::test::lc::DraftCfg cfg;
    cfg.n_layer = 1, cfg.block_size = 4, cfg.lc_hidden = tona::test::lc::D, cfg.lc_topk = 2;
    cfg.lc_heads = 2, cfg.lc_layers = 1, cfg.lc_factor = 4, cfg.lc_mlp = 4, cfg.with_scales = false;
    tona::ref::DFlash dfl(tona::Gguf(tona::test::lc::write_draft(dir, "dfl.gguf", cfg)), *model);
    const tona::Tokenizer tok(model->gguf());
    const auto& chat = tona::server::chat_format(model->chat_family());

    MultiSlotDFlashBackend be;
    be.token_rule = [](const std::vector<int32_t>&, uint64_t) { return 7; };
    tona::server::Generator gen(*model, be, &dfl, tok, chat);

    const std::vector<int32_t> p1 = {4, 5, 6, 7};
    gen.use_slot(1);
    gen.prefill(p1);

    const std::vector<int32_t> p0 = {2, 3, 4, 5};
    gen.use_slot(0);
    gen.prefill(p0);
    auto s0 = gen.begin(20, [](int32_t) { return true; });
    EXPECT(s0->slot == 0);
    // Pass 1 on slot 0: drafts 3 tokens {7, 7, 7}, all 3 accepted -> pending_[0] = 3 + 1 = 4.
    gen.advance({s0.get()});
    EXPECT(!s0->done);
    be.draft_calls.clear();

    // Switch to slot 1 (exact cache hit prefill + max_tokens=1 finish): must not call draft() on slot 1 or zero slot 0.
    gen.use_slot(1);
    gen.prefill(p1);
    auto s1 = gen.begin(1, [](int32_t) { return true; });
    EXPECT(s1->slot == 1);
    gen.advance({s1.get()});
    EXPECT(s1->done);
    EXPECT(be.draft_calls.empty());

    // Pass 2 on slot 0 must pass its exact saved pending count (a0 + 1 == 4) to backend.draft().
    gen.advance({s0.get()});
    EXPECT(be.draft_calls.size() == 1);
    EXPECT(be.draft_calls[0].slot == 0 && be.draft_calls[0].m == 4 && be.draft_calls[0].has_emb &&
           be.draft_calls[0].nb == 4);
}

void test_recover_preserves_other_slot_pending() {
    const tona::test::TempDir dir("draft-recover-slot");
    const auto model = tona::load_model(tona::test::lc::write_tiny_bolt(dir, "tiny.gguf"));
    tona::test::lc::DraftCfg cfg;
    cfg.n_layer = 1, cfg.block_size = 4, cfg.lc_hidden = tona::test::lc::D, cfg.lc_topk = 2;
    cfg.lc_heads = 2, cfg.lc_layers = 1, cfg.lc_factor = 4, cfg.lc_mlp = 4, cfg.with_scales = false;
    tona::ref::DFlash dfl(tona::Gguf(tona::test::lc::write_draft(dir, "dfl.gguf", cfg)), *model);
    const tona::Tokenizer tok(model->gguf());
    const auto& chat = tona::server::chat_format(model->chat_family());

    MultiSlotDFlashBackend be;
    be.chunk = 64;
    be.token_rule = [](const std::vector<int32_t>&, uint64_t) { return 7; };
    tona::server::Generator gen(*model, be, &dfl, tok, chat);

    // Slot 0 and slot 1 both build pending_[slot] == 4 after pass 1.
    gen.use_slot(0);
    gen.prefill({2, 3, 4, 5});
    auto s0 = gen.begin(20, [](int32_t) { return true; });
    gen.advance({s0.get()});
    EXPECT(!s0->done);

    gen.use_slot(1);
    gen.prefill({4, 5, 6, 7});
    auto s1 = gen.begin(20, [](int32_t) { return true; });
    gen.advance({s1.get()});
    EXPECT(!s1->done);
    be.draft_calls.clear();

    // Recovering slot 1 must clear pending_[1] without touching pending_[0].
    gen.use_slot(1);
    gen.recover();
    const std::vector<int32_t> p_long(80, 3);
    tona::server::PrefillSession sess = gen.begin_prefill(p_long, {0});
    EXPECT(sess.slot == 1 && !sess.done());
    EXPECT(be.draft_calls.empty());  // no stray drain because recover() cleared pending_[1]

    gen.advance({s0.get()});
    EXPECT(be.draft_calls.size() == 1);
    EXPECT(be.draft_calls[0].slot == 0 && be.draft_calls[0].m == 4 && be.draft_calls[0].has_emb &&
           be.draft_calls[0].nb == 4);
}

void test_abort_prefill_recover_preserves_other_slot_pending() {
    const tona::test::TempDir dir("draft-abort-prefill-slot");
    const auto model = tona::load_model(tona::test::lc::write_tiny_bolt(dir, "tiny.gguf"));
    tona::test::lc::DraftCfg cfg;
    cfg.n_layer = 1, cfg.block_size = 4, cfg.lc_hidden = tona::test::lc::D, cfg.lc_topk = 2;
    cfg.lc_heads = 2, cfg.lc_layers = 1, cfg.lc_factor = 4, cfg.lc_mlp = 4, cfg.with_scales = false;
    tona::ref::DFlash dfl(tona::Gguf(tona::test::lc::write_draft(dir, "dfl.gguf", cfg)), *model);
    const tona::Tokenizer tok(model->gguf());
    const auto& chat = tona::server::chat_format(model->chat_family());

    MultiSlotDFlashBackend be;
    be.chunk = 64;
    be.token_rule = [](const std::vector<int32_t>&, uint64_t) { return 7; };
    tona::server::Generator gen(*model, be, &dfl, tok, chat);

    gen.use_slot(0);
    gen.prefill({2, 3, 4, 5});
    auto s0 = gen.begin(20, [](int32_t) { return true; });
    gen.advance({s0.get()});
    EXPECT(!s0->done);
    be.draft_calls.clear();

    // Start and abort-with-recover an interleaved prefill on slot 1 while slot 0 holds pending_[0] == 4.
    const std::vector<int32_t> p_long(80, 3);
    tona::server::PrefillSession sess = gen.begin_prefill(p_long, {0});
    EXPECT(sess.slot == 1 && !sess.done());
    gen.abort_prefill(sess, true);
    EXPECT(sess.done() && sess.slot == -1);
    EXPECT(be.draft_calls.empty());

    // Pass 2 on slot 0 must still pass its saved pending count (4) to backend.draft().
    gen.advance({s0.get()});
    EXPECT(be.draft_calls.size() == 1);
    EXPECT(be.draft_calls[0].slot == 0 && be.draft_calls[0].m == 4 && be.draft_calls[0].has_emb &&
           be.draft_calls[0].nb == 4);
}

}  // namespace

int main() {
    tona::test::set_env("TONA_DETERMINISTIC", "1");  // before the first deterministic() call: the value is cached
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "0");
    return tona::test::run("test_draft_state", [] {
        test_discard_running_leaves_a_fresh_draft_state();
        test_warm_up_disabled_and_recovery();
        test_warm_up_happy_path_resets_state();
        test_pending_is_per_slot();
        test_recover_preserves_other_slot_pending();
        test_abort_prefill_recover_preserves_other_slot_pending();
    });
}
