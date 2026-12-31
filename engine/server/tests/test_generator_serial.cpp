// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Generator::advance with PassCosts::serial_multi false (shared BMAX pass, reference) against true (one BMAX pass per
// slot, Metal, #5): verifies that serial_multi lets each slot plan its own draft width up to BMAX while keeping single-
// stream behavior and generated tokens identical.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/backend.h"
#include "core/image_rows.h"
#include "gguf/gguf.h"
#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_base.h"
#include "server/generator.h"
#include "testing/test_support.h"

namespace {

using namespace tona;
using tona::test::GgufWriter;

constexpr uint32_t VOCAB = 32;
constexpr int32_t EOS_ID = 0;

void write_tiny_vocab(const std::filesystem::path& path) {
    std::vector<std::string> toks;
    std::vector<int32_t> types;
    for (uint32_t i = 0; i < VOCAB; i++) {
        toks.push_back(i == EOS_ID ? "<eos>" : std::string(1, (char)('a' + (i % 26))));
        types.push_back(i == EOS_ID ? 3 : 1);
    }
    GgufWriter w;
    w.header(0, 7);
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "qwen35");
    w.kv_arr_str("tokenizer.ggml.tokens", toks);
    w.kv_arr_i32("tokenizer.ggml.token_type", types);
    w.kv_arr_str("tokenizer.ggml.merges", {});
    w.kv_u32("tokenizer.ggml.eos_token_id", EOS_ID);
    w.kv_str("general.architecture", "test");
    w.save(path);
}

class FakeModel final : public ModelBase {
public:
    explicit FakeModel(const std::string& path) : ModelBase(ArchId::Qwen4Exp, path) {
        set_dims({VOCAB, 16, 1, 256, 10000.f, 1e-6f});
    }
    WeightPlan plan() const override { return {}; }
    T embedding_table() const override { return {}; }
    T lm_head() const override { return {}; }
    ChatFamily chat_family() const override { return ChatFamily::Qwen35; }
    MtpSource mtp_source() const override { return MtpSource::EmbeddedInModel; }
    void fingerprint(Hasher&) const override {}
    std::string describe() const override { return "fake"; }
};

class FakeChat final : public server::ChatFormat {
public:
    FakeChat() = default;
    // Thinking tokens by their text: the model writes `open` itself (empty: the prompt opens), `end` closes, `close` is
    // forced when the thinking budget runs out
    FakeChat(std::string open, std::string end, std::string close)
        : open_(std::move(open)), end_(std::move(end)), close_(std::move(close)) {}
    std::vector<server::ChatPiece> render_pieces(const std::vector<server::Message>&, const server::json&, bool,
                                                 const std::string&) const override {
        return {};
    }
    std::unique_ptr<server::OutputParser> make_parser(bool, const server::json&) const override { return nullptr; }
    std::string_view turn_start() const override { return ""; }
    std::vector<std::string_view> stop_texts() const override { return {}; }
    std::string_view think_end() const override { return end_; }
    std::string think_close(bool) const override { return close_; }
    std::string_view think_open() const override { return open_; }

private:
    std::string open_, end_, close_;
};

// Deterministic toy backend: token at position p always predicts next_tok(slot, p), and the MTP head proposes the same
// token with q = 0.99 so every draft is accepted. Records every forward_multi call's per-slot widths.
class FakeBackend final : public backend::Backend {
public:
    explicit FakeBackend(bool serial_multi, int64_t ctx = 256) : ctx_(ctx) {
        const double ms[backend::BMAX + 1] = {0, 42.4, 59.7, 75.0, 85.0, 99.7, 114.4, 127.4, 139.8};
        std::copy(ms, ms + backend::BMAX + 1, costs_.pass);
        std::copy(ms, ms + backend::BMAX + 1, costs_.multi);
        costs_.step = 2.13, costs_.fill = 4.0, costs_.serial_multi = serial_multi;
    }

    static int32_t next_tok(int slot, int64_t pos) { return 1 + (int32_t)((int64_t{slot} * 7 + pos) % (VOCAB - 1)); }

    backend::Info info() const override { return {.name = "fake"}; }
    const backend::Stats& stats() const override { return stats_; }
    const float* forward(const int32_t* tokens, int nb) override { return forward_multi(&slot_, &nb, 1, tokens); }
    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        int sum = 0;
        std::vector<int> widths(n, n + k);
        for (int i = 0; i < k; i++) {
            EXPECT(n[i] >= 1 && n[i] <= backend::BMAX);
            sum += n[i];
        }
        calls_.push_back(std::move(widths));
        passed_.insert(passed_.end(), tok, tok + sum);
        logits_.assign((size_t)sum * VOCAB, 0.0f);
        int row = 0;
        for (int i = 0; i < k; i++) {
            Slot& s = slots_[slots[i]];
            s.pass.assign(tok + row, tok + row + n[i]);
            for (int b = 0; b < n[i]; b++) {
                const int32_t want = next_tok(slots[i], s.pos + b + 1);
                logits_[(size_t)(row + b) * VOCAB + want] = 10.0f;
            }
            row += n[i];
        }
        return logits_.data();
    }
    void commit(int m) override {
        Slot& s = slots_[slot_];
        s.tokens.insert(s.tokens.end(), s.pass.begin(), s.pass.begin() + m);
        s.pos += m;
        s.pass.clear();
    }
    void prefill(const int32_t* tokens, int n, std::vector<float>*) override {
        Slot& s = slots_[slot_];
        s.tokens.assign(tokens, tokens + n);
        s.pos = n;
    }
    int prefill_chunk() const override { return 0; }
    void reset() override { slots_[slot_] = {}; }
    void recover() override { reset(); }
    int64_t pos() const override { return slots_[slot_].pos; }
    int64_t max_ctx() const override { return ctx_; }
    const std::vector<int32_t>& tokens() const override { return slots_[slot_].tokens; }
    void save_state() override {}
    void load_state() override {}
    bool has_state() const override { return false; }
    const std::vector<int32_t>& snap_tokens() const override { return empty_; }
    const std::vector<int32_t>& snap_tokens_of(int) const override { return empty_; }
    void stash(backend::HostSnap&) const override {}
    size_t stash_bytes() const override { return 0; }
    void unstash(const backend::HostSnap&) override {}
    bool snap_fits(const backend::HostSnap&) const override { return false; }
    size_t state_bytes() const override { return 0; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return 0; }
    int seqs() const override { return backend::SMAX; }
    int slot() const override { return slot_; }
    void use_slot(int s) override { slot_ = s; }
    void draft(int, const float*, int) override {}
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }
    bool has_mtp() const override { return mtp; }
    const backend::PassCosts* pass_costs() const override { return &costs_; }
    backend::MtpPick mtp_fill(int32_t next) override {
        if (next < 0) return {};
        slots_[slot_].mtp_pos = slots_[slot_].pos + 1;
        return {next_tok(slot_, slots_[slot_].mtp_pos), 0.99};
    }
    backend::MtpPick mtp_step(int32_t) override {
        slots_[slot_].mtp_pos++;
        return {next_tok(slot_, slots_[slot_].mtp_pos), 0.99};
    }
    void mtp_step_multi(const int* slots, const int32_t* toks, int k, backend::MtpPick* out) override {
        const int was = slot_;
        for (int i = 0; i < k; i++) slot_ = slots[i], out[i] = mtp_step(toks[i]);
        slot_ = was;
    }
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }
    bool kv_reserve(int64_t positions) override { return kv_room < 0 || positions <= kv_room; }

    bool mtp = true;       // false: a model without a drafter
    int64_t kv_room = -1;  // < 0: the whole context, else the positions the KV can grow to
    const std::vector<std::vector<int>>& calls() const { return calls_; }
    const std::vector<int32_t>& passed() const { return passed_; }
    void forget_passed() { passed_.clear(); }

private:
    struct Slot {
        std::vector<int32_t> tokens, pass;
        int64_t pos = 0, mtp_pos = 0;
    };
    Slot slots_[backend::SMAX];
    int slot_ = 0;
    int64_t ctx_;
    backend::PassCosts costs_;
    backend::Stats stats_;
    std::vector<float> logits_;
    std::vector<int32_t> empty_;
    std::vector<std::vector<int>> calls_;
    std::vector<int32_t> passed_;
};

struct RunOut {
    std::vector<std::vector<int32_t>> emitted;
    std::vector<std::vector<int>> calls;
};

RunOut run_streams(const std::string& gguf_path, int n_streams, int max_tok, bool serial_multi) {
    FakeModel m(gguf_path);
    Tokenizer tok(m.gguf());
    FakeChat chat;
    FakeBackend be(serial_multi);
    server::Generator gen(m, be, nullptr, tok, chat);
    RunOut out;
    out.emitted.resize((size_t)n_streams);
    std::vector<std::unique_ptr<server::Stream>> own;
    std::vector<server::Stream*> live;
    for (int s = 0; s < n_streams; s++) {
        be.use_slot(s);
        gen.prefill({1 + s, 2 + s});
        own.push_back(gen.begin(
            max_tok,
            [&out, s](int32_t t) {
                out.emitted[(size_t)s].push_back(t);
                return true;
            },
            server::Sampling{}));
        live.push_back(own.back().get());
    }
    while (std::any_of(live.begin(), live.end(), [](const server::Stream* s) { return !s->done; })) gen.advance(live);
    out.calls = be.calls();
    return out;
}

void test_serial_vs_shared(const std::string& gguf_path) {
    // 1 stream: identical widths and identical tokens regardless of serial_multi
    const RunOut one_sh = run_streams(gguf_path, 1, 24, false);
    const RunOut one_sr = run_streams(gguf_path, 1, 24, true);
    EXPECT(one_sh.emitted == one_sr.emitted && one_sh.calls == one_sr.calls);

    // 4 streams: shared caps sum(widths) <= BMAX (8); serial_multi lets each slot draft independently (sum > BMAX)
    const RunOut four_sh = run_streams(gguf_path, 4, 24, false);
    const RunOut four_sr = run_streams(gguf_path, 4, 24, true);
    EXPECT(four_sh.emitted == four_sr.emitted);
    int max_sum_sh = 0, max_sum_sr = 0;
    for (const auto& w : four_sh.calls) {
        int s = 0;
        for (int v : w) s += v;
        max_sum_sh = std::max(max_sum_sh, s);
    }
    for (const auto& w : four_sr.calls) {
        int s = 0;
        for (int v : w) s += v;
        max_sum_sr = std::max(max_sum_sr, s);
    }
    EXPECT(max_sum_sh <= backend::BMAX);
    EXPECT(max_sum_sr > backend::BMAX);
    EXPECT(four_sr.calls.size() < four_sh.calls.size());
}

// History drafts must never carry virtual image ids: the backend rejects ids outside the vocabulary and the engine
// would fail every active stream. The prompt repeats "1 2 3 4" followed by image ids so a suffix match lands on them.
void test_history_draft_has_no_virtual_ids(const std::string& gguf_path) {
    const int32_t img = backend::kVirtualIdBase + 5;
    int checked = 0;
    for (int pad = 0; pad < 31; pad++) {
        FakeModel m(gguf_path);
        Tokenizer tok(m.gguf());
        FakeChat chat;
        FakeBackend be(false);
        server::Generator gen(m, be, nullptr, tok, chat);
        std::vector<int32_t> prompt(pad, 9);
        for (int rep = 0; rep < 3; rep++) {
            for (int32_t t : {1, 2, 3, 4, 5}) prompt.push_back(t);
            for (int i = 0; i < 12; i++) prompt.push_back(img + i);
        }
        for (int32_t t : {1, 2, 3, 4}) prompt.push_back(t);
        be.use_slot(0);
        gen.prefill(prompt);
        be.forget_passed();  // the fake runs the prompt through forward; only the decode passes carry drafts
        auto st = gen.begin(24, [](int32_t) { return true; }, server::Sampling{});
        std::vector<server::Stream*> live{st.get()};
        while (!st->done) gen.advance(live);
        for (int32_t t : be.passed()) {
            EXPECT(t >= 0 && t < (int32_t)VOCAB);
            checked++;
        }
    }
    EXPECT(checked > 0);
}

// The fake model emits ids 1..31 in turn. Thinking opens with id 8 ("i") and ends with id 20 ("u"); the forced close is
// "ug". The budget counts tokens after the model's own opening token and forces the close at the budget, also when
// drafts are accepted several to a pass; a reply that never opens thinking is not cut.
struct ThinkRun {
    std::vector<int32_t> emitted;
    int widest = 0;
};

ThinkRun run_think(const std::string& gguf_path, const char* open, int budget, bool start_in_think, int max_tok,
                   bool mtp = true) {
    FakeModel m(gguf_path);
    Tokenizer tok(m.gguf());
    FakeChat chat(open, "u", "ug");
    FakeBackend be(false);
    be.mtp = mtp;
    server::Generator gen(m, be, nullptr, tok, chat);
    ThinkRun r;
    be.use_slot(0);
    gen.prefill({1, 2});
    server::Sampling smp;
    smp.think_budget = budget, smp.start_in_think = start_in_think;
    auto st = gen.begin(max_tok, [&r](int32_t t) { return r.emitted.push_back(t), true; }, smp);
    std::vector<server::Stream*> live{st.get()};
    while (!st->done) gen.advance(live);
    for (const auto& c : be.calls())
        for (const int w : c) r.widest = std::max(r.widest, w);
    return r;
}

// Index of the forced close "u" "g" (ids 20 and 6, never adjacent in the fake's own sequence), -1 if absent
int forced_at(const std::vector<int32_t>& v) {
    for (size_t i = 0; i + 1 < v.size(); i++)
        if (v[i] == 20 && v[i + 1] == 6) return (int)i;
    return -1;
}

void test_think_reserve(const std::string& gguf_path) {
    const ThinkRun ref = run_think(gguf_path, "", -1, false, 120);
    const auto at = [&](int32_t id) {
        return (int)(std::find(ref.emitted.begin(), ref.emitted.end(), id) - ref.emitted.begin());
    };
    const int open = at(8), end = at(20);
    EXPECT(open < end && end < 60 && ref.widest > 1);  // the fake accepts drafts: the budget is checked per token
    // Waiting for the model's own opening token: the 5 tokens after it are thinking, the close follows
    const ThinkRun cut = run_think(gguf_path, "i", 5, false, 120);
    EXPECT(std::equal(ref.emitted.begin(), ref.emitted.begin() + open + 6, cut.emitted.begin()));
    const int forced = forced_at(cut.emitted);  // "u" then "g", right after the budget
    EXPECT(forced == open + 6 && forced_at(ref.emitted) < 0 && cut.widest > 1);
    // Without the model's own token the count starts at the first token (a prompt-opened block)
    const ThinkRun prompt = run_think(gguf_path, "", 5, true, 120);
    EXPECT(forced_at(prompt.emitted) == 5);
    // A reply that ends before the model opens thinking is sent whole
    const ThinkRun brief = run_think(gguf_path, "i", 5, false, open);
    EXPECT(brief.emitted == std::vector<int32_t>(ref.emitted.begin(), ref.emitted.begin() + open));
    // The close does not depend on a drafter: same tokens with and without one
    EXPECT(run_think(gguf_path, "i", 5, false, 120, false).emitted == cut.emitted &&
           run_think(gguf_path, "", 5, true, 120, false).emitted == prompt.emitted);
    // A block that closes by itself within the budget is not cut, and the next block gets what is left
    const ThinkRun roomy = run_think(gguf_path, "i", 1000, false, 120);
    EXPECT(roomy.emitted == ref.emitted);
}

// The close of the thinking budget is the same token sequence with a drafter, without one, and with one that switches
// off in the middle of the close; a stop in the middle of it ends both at the same token; the log-probabilities count
// every forced token once in each
struct CloseRun {
    std::vector<int32_t> emitted;
    size_t logprobs = 0;
    server::Stop why = server::Stop::length;
};

enum class Drafter { on, off, off_mid_close };

CloseRun run_close(const std::string& gguf_path, Drafter mode, size_t stop_after) {
    FakeModel m(gguf_path);
    Tokenizer tok(m.gguf());
    FakeChat chat("i", "u", "ugaaaa");
    FakeBackend be(false);
    be.mtp = mode == Drafter::on;
    server::Generator gen(m, be, nullptr, tok, chat);
    CloseRun r;
    be.use_slot(0);
    gen.prefill({1, 2});
    server::Sampling smp;
    smp.think_budget = 5, smp.logprobs = 0;
    smp.logprob_sink = [&r](const server::TokenLogprob&) { r.logprobs++; };
    auto st = gen.begin(
        80,
        [&](int32_t t) {
            r.emitted.push_back(t);
            if (mode == Drafter::off_mid_close && t == 20) be.mtp = false;  // the first token of the close
            return r.emitted.size() < stop_after;
        },
        smp);
    std::vector<server::Stream*> live{st.get()};
    while (!st->done) gen.advance(live);
    r.why = st->why;
    return r;
}

void test_think_close_same_tokens(const std::string& gguf_path) {
    const CloseRun on = run_close(gguf_path, Drafter::on, 1000);
    for (const Drafter d : {Drafter::off, Drafter::off_mid_close}) {
        const CloseRun r = run_close(gguf_path, d, 1000);
        EXPECT(on.logprobs == on.emitted.size() && r.emitted == on.emitted && r.logprobs == on.logprobs &&
               r.why == on.why);
    }
    EXPECT(forced_at(on.emitted) >= 0);
    // The client leaves inside the close
    const size_t cut = (size_t)forced_at(on.emitted) + 3;
    const CloseRun a = run_close(gguf_path, Drafter::on, cut), b = run_close(gguf_path, Drafter::off, cut);
    EXPECT(a.emitted.size() == cut && a.emitted == b.emitted && a.why == b.why && a.why == server::Stop::callback &&
           a.logprobs == b.logprobs);
}

// A KV that cannot grow further ends the answer with the length reason between passes, after the same tokens as
// without the limit; a prompt that does not fit is refused before the request starts
void test_kv_reserve(const std::string& gguf_path) {
    FakeModel m(gguf_path);
    Tokenizer tok(m.gguf());
    FakeChat chat;
    auto run = [&](int64_t room) {
        FakeBackend be(false);
        be.kv_room = room;
        server::Generator gen(m, be, nullptr, tok, chat);
        be.use_slot(0);
        gen.prefill({1, 2});
        std::vector<int32_t> out;
        auto st = gen.begin(200, [&out](int32_t t) { return out.push_back(t), true; }, server::Sampling{});
        std::vector<server::Stream*> live{st.get()};
        while (!st->done) gen.advance(live);
        return std::pair{out, st->why};
    };
    const auto [full, why_full] = run(-1);
    const auto [cut, why_cut] = run(60);
    EXPECT(why_cut == server::Stop::length && cut.size() < full.size() && cut.size() + 2 + backend::BMAX >= 60);
    EXPECT(std::equal(cut.begin(), cut.end(), full.begin()));
    FakeBackend be(false);
    be.kv_room = 40;
    server::Generator gen(m, be, nullptr, tok, chat);
    bool refused = false;
    try {
        gen.select_slot(std::vector<int32_t>(40, 3), {});
    } catch (const std::runtime_error&) {
        refused = true;
    }
    EXPECT(refused);
    gen.select_slot(std::vector<int32_t>(20, 3), {});  // fits: no throw
}

// The fake model repeats a 31-token unit forever. TONA_LOOP_GUARD=off sends every token; by default the reply ends with
// Stop::loop where the run reaches the bound, and what it sent is a prefix of the full reply: nothing is taken back.
struct LoopRun {
    std::vector<int32_t> emitted;
    server::Stop why = server::Stop::length;
    int64_t stopped = 0;
};

LoopRun run_loop_guard(const std::string& gguf_path, const char* mode, int max_tok) {
    if (mode)
        tona::test::set_env("TONA_LOOP_GUARD", mode);
    else
        tona::test::unset_env("TONA_LOOP_GUARD");
    FakeModel m(gguf_path);
    Tokenizer tok(m.gguf());
    FakeChat chat;
    FakeBackend be(false, 20000);
    server::Generator gen(m, be, nullptr, tok, chat);
    LoopRun r;
    be.use_slot(0);
    gen.prefill({1, 2});
    auto st = gen.begin(max_tok, [&r](int32_t t) { return r.emitted.push_back(t), true; }, server::Sampling{});
    std::vector<server::Stream*> live{st.get()};
    while (!st->done) gen.advance(live);
    r.why = st->why, r.stopped = gen.loops_stopped();
    tona::test::unset_env("TONA_LOOP_GUARD");
    return r;
}

void test_loop_guard_modes(const std::string& gguf_path) {
    const int bound = server::LoopConfig{}.min_span, budget = 2 * bound;
    const LoopRun off = run_loop_guard(gguf_path, "off", budget);
    const LoopRun on = run_loop_guard(gguf_path, nullptr, budget);
    EXPECT((int)off.emitted.size() == budget && off.stopped == 0 && off.why == server::Stop::length);
    EXPECT(on.why == server::Stop::loop && on.stopped == 1);
    EXPECT((int)on.emitted.size() >= bound && (int)on.emitted.size() < bound + 64);
    EXPECT(std::equal(on.emitted.begin(), on.emitted.end(), off.emitted.begin()));
    // A reply that ends below the bound is not touched
    const LoopRun brief = run_loop_guard(gguf_path, nullptr, bound / 2);
    EXPECT(brief.emitted == std::vector<int32_t>(off.emitted.begin(), off.emitted.begin() + bound / 2));
    EXPECT(brief.stopped == 0 && brief.why == server::Stop::length);
}

}  // namespace

int main() {
    return tona::test::run("generator_serial", [] {
        tona::test::TempDir dir("gen-serial");
        const auto p = dir.path() / "tiny.gguf";
        write_tiny_vocab(p);
        test_serial_vs_shared(p.string());
        test_history_draft_has_no_virtual_ids(p.string());
        test_think_reserve(p.string());
        test_think_close_same_tokens(p.string());
        test_kv_reserve(p.string());
        test_loop_guard_modes(p.string());
    });
}
