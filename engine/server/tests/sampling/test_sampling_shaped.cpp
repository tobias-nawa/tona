// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Penalties, logit_bias and min_p in the sampler, and speculative decoding with them: a toy model whose next-token
// logits depend on the last token only, a drafter whose proposal differs from the model, and a reference that draws one
// token at a time. Greedy output with drafts must equal the reference token for token; sampled output with drafts must
// have the distribution of the reference (the model's), computed here by enumeration.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/backend.h"
#include "gguf/gguf.h"
#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_base.h"
#include "server/generator.h"
#include "server/sample/logit_shaping.h"
#include "testing/test_support.h"

namespace {

using namespace tona;
using tona::test::GgufWriter;

constexpr uint32_t VOCAB = 12;
constexpr int32_t EOS_ID = 0;

void write_tiny_vocab(const std::filesystem::path& path) {
    std::vector<std::string> toks;
    std::vector<int32_t> types;
    for (uint32_t i = 0; i < VOCAB; i++) {
        toks.push_back(i == EOS_ID ? "<eos>" : std::string(1, (char)('a' + i)));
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

// The toy model: the logits of the next token depend on the last token
float base_logit(int32_t last, int32_t v) {
    if (v == EOS_ID) return -30.0f;
    return 2.5f * std::sin(1.3f * (float)last + 0.9f * (float)v * (float)(last % 5 + 1));
}

// How the drafter's proposal relates to the model: close, or the opposite
enum class Drafter { close, opposite };

float draft_logit(Drafter d, int32_t last, int32_t v) {
    const float b = base_logit(last, v);
    return d == Drafter::close ? 0.6f * b : (v == EOS_ID ? -30.0f : -b);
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
    std::vector<server::ChatPiece> render_pieces(const std::vector<server::Message>&, const server::json&, bool,
                                                 const std::string&) const override {
        return {};
    }
    std::unique_ptr<server::OutputParser> make_parser(bool, const server::json&) const override { return nullptr; }
    std::string_view turn_start() const override { return ""; }
    std::vector<std::string_view> stop_texts() const override { return {}; }
    std::string_view think_end() const override { return ""; }
    std::string think_close(bool) const override { return ""; }
};

class FakeBackend final : public backend::Backend {
public:
    explicit FakeBackend(Drafter d) : drafter_(d) {
        const double ms[backend::BMAX + 1] = {0, 42.4, 59.7, 75.0, 85.0, 99.7, 114.4, 127.4, 139.8};
        std::copy(ms, ms + backend::BMAX + 1, costs_.pass);
        std::copy(ms, ms + backend::BMAX + 1, costs_.multi);
        costs_.step = 2.13, costs_.fill = 4.0;
    }
    backend::Info info() const override { return {"fake", 0, 0, 0, false, 0}; }
    const backend::Stats& stats() const override { return stats_; }
    const float* forward(const int32_t* tokens, int nb) override { return forward_multi(&slot_, &nb, 1, tokens); }
    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        int sum = 0;
        for (int i = 0; i < k; i++) sum += n[i], max_width_ = std::max(max_width_, n[i]);
        logits_.assign((size_t)sum * VOCAB, 0.0f);
        int row = 0;
        for (int i = 0; i < k; i++) {
            Slot& s = slots_[slots[i]];
            s.pass.assign(tok + row, tok + row + n[i]);
            for (int b = 0; b < n[i]; b++)
                for (int32_t v = 0; v < (int32_t)VOCAB; v++)
                    logits_[(size_t)(row + b) * VOCAB + v] = base_logit(tok[row + b], v);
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
    int64_t max_ctx() const override { return 256; }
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
    bool has_mtp() const override { return true; }
    const backend::PassCosts* pass_costs() const override { return &costs_; }
    int max_width() const { return max_width_; }
    backend::MtpPick mtp_fill(int32_t next) override {
        if (next < 0) return {};
        return step_to(next);
    }
    backend::MtpPick mtp_step(int32_t tok) override { return step_to(tok); }
    void mtp_step_multi(const int* slots, const int32_t* toks, int k, backend::MtpPick* out) override {
        const int was = slot_;
        for (int i = 0; i < k; i++) slot_ = slots[i], out[i] = mtp_step(toks[i]);
        slot_ = was;
    }
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return mtp_.data(); }
    size_t mtp_rows() const override { return VOCAB; }
    int32_t mtp_token(size_t r) const override { return (int32_t)r; }

private:
    // The drafter's rows for the token that follows `last`; its own pick is the largest of them
    backend::MtpPick step_to(int32_t last) {
        mtp_.resize(VOCAB);
        int32_t best = 0;
        for (int32_t v = 0; v < (int32_t)VOCAB; v++) {
            mtp_[(size_t)v] = draft_logit(drafter_, last, v);
            if (mtp_[(size_t)v] > mtp_[(size_t)best]) best = v;
        }
        return {best, 0.5};
    }
    struct Slot {
        std::vector<int32_t> tokens, pass;
        int64_t pos = 0;
    };
    Slot slots_[backend::SMAX];
    int slot_ = 0;
    Drafter drafter_;
    int max_width_ = 0;
    backend::PassCosts costs_;
    backend::Stats stats_;
    std::vector<float> logits_, mtp_;
    std::vector<int32_t> empty_;
};

const std::vector<int32_t>& prompt_tokens() {
    static const std::vector<int32_t> p = {1, 2};
    return p;
}

std::vector<float> row_of(int32_t last) {
    std::vector<float> r(VOCAB);
    for (int32_t v = 0; v < (int32_t)VOCAB; v++) r[(size_t)v] = base_logit(last, v);
    return r;
}

server::Sampling shaped_sampling() {
    server::Sampling s;
    s.temperature = 1.0f, s.top_k = 0, s.top_p = 1.0f, s.min_p = 0.04f;
    s.presence_penalty = 0.7f, s.frequency_penalty = 0.4f, s.repetition_penalty = 1.3f;
    s.logit_bias = std::make_shared<const std::vector<std::pair<int32_t, float>>>(
        std::vector<std::pair<int32_t, float>>{{5, 1.0f}, {7, -0.5f}});
    return s;
}

// What the model alone would give: one token at a time, the penalties from the tokens so far
server::Dist reference_dist(const server::Sampling& s, const std::vector<int32_t>& out, int32_t last) {
    server::TokenHistory h;
    h.start(s, VOCAB, prompt_tokens());
    for (const int32_t t : out) h.add(t);
    const std::vector<float> r = row_of(last);
    return server::make_dist(h.shape(s, r.data(), VOCAB), VOCAB, s);
}

std::vector<int32_t> reference_greedy(server::Sampling s, int n) {
    s.temperature = 0;
    server::TokenHistory h;
    h.start(s, VOCAB, prompt_tokens());
    std::vector<int32_t> out;
    int32_t last = prompt_tokens().back();
    for (int i = 0; i < n; i++) {
        const std::vector<float> r = row_of(last);
        last = server::argmax(h.shape(s, r.data(), VOCAB), VOCAB);
        out.push_back(last);
        h.add(last);
    }
    return out;
}

struct Rig {
    explicit Rig(const std::string& gguf, Drafter d)
        : model(gguf), tok(model.gguf()), be(d), gen(model, be, nullptr, tok, chat) {}
    std::vector<int32_t> run(const server::Sampling& s, int n) {
        be.use_slot(0);
        gen.prefill(prompt_tokens());
        std::vector<int32_t> out;
        auto st = gen.begin(
            n,
            [&out](int32_t t) {
                out.push_back(t);
                return true;
            },
            s);
        std::vector<server::Stream*> live{st.get()};
        while (!st->done) gen.advance(live);
        return out;
    }
    FakeModel model;
    Tokenizer tok;
    FakeChat chat;
    FakeBackend be;
    server::Generator gen;
};

void test_shape_arithmetic() {
    server::Sampling s;
    s.repetition_penalty = 2.0f, s.presence_penalty = 0.5f, s.frequency_penalty = 0.25f;
    s.logit_bias = std::make_shared<const std::vector<std::pair<int32_t, float>>>(
        std::vector<std::pair<int32_t, float>>{{4, 3.0f}});
    server::TokenHistory h;
    h.start(s, 6, {1, 2});  // prompt tokens: repetition only
    h.add(3), h.add(3), h.add(2);
    const float row[6] = {1.0f, 4.0f, -2.0f, 6.0f, 1.0f, 0.0f};
    const float* o = h.shape(s, row, 6);
    EXPECT(o[0] == 1.0f && o[5] == 0.0f);
    EXPECT(o[1] == 2.0f);                              // prompt only: 4 / 2
    EXPECT(o[4] == 4.0f);                              // bias first: 1 + 3, no penalty
    EXPECT(o[3] == 6.0f / 2.0f - (2 * 0.25f + 0.5f));  // answer twice: repetition, then frequency and presence
    EXPECT(o[2] == -2.0f * 2.0f - (0.25f + 0.5f));     // prompt and answer once: penalized once, negative logit
    h.remove(3);
    EXPECT(h.shape(s, row, 6)[3] == 6.0f / 2.0f - (0.25f + 0.5f));
}

// A prompt that lists many tokens takes the dense pass over the row, a short one the sparse walk: both must give the
// floats of repetition_penalized() for every token, including zeros, negative zero, infinities and NaN
void test_dense_and_sparse_prompt_penalty_agree() {
    constexpr size_t V = 2048;
    std::vector<float> row(V);
    for (size_t i = 0; i < V; i++) row[i] = static_cast<float>((i * 7919) % 401) / 20.0f - 10.0f;
    row[0] = 0.0f, row[1] = -0.0f, row[2] = INFINITY, row[3] = -INFINITY, row[4] = NAN, row[5] = 1e-40f;
    for (const size_t listed : {size_t{8}, size_t{V / 32}, size_t{V / 16}, size_t{V / 2}, V}) {
        std::vector<int32_t> prompt;
        prompt.reserve(listed);
        for (size_t i = 0; i < listed; i++) prompt.push_back(static_cast<int32_t>((i * 5) % V));
        server::Sampling s;
        s.repetition_penalty = 1.3f;
        server::TokenHistory h;
        h.start(s, V, prompt);
        std::vector<uint8_t> in(V, 0);
        for (const int32_t t : prompt) in[t] = 1;
        const float* o = h.shape(s, row.data(), V);
        for (size_t i = 0; i < V; i++) {
            const float want = in[i] ? tona::logit::repetition_penalized(row[i], 1.3f) : row[i];
            if (std::isnan(want)) {
                EXPECT(std::isnan(o[i]));
            } else {
                EXPECT(std::bit_cast<uint32_t>(o[i]) == std::bit_cast<uint32_t>(want));
            }
        }
    }
}

void test_min_p_cuts_by_the_largest_probability() {
    server::Sampling s;
    s.temperature = 2.0f, s.min_p = 0.5f;
    const float row[4] = {4.0f, 2.0f, 0.0f, -4.0f};  // weights 1, e^-1, e^-2, e^-4 at T = 2
    const server::Dist d = server::make_dist(row, 4, s);
    EXPECT(d.tok.size() == 1 || d.tok.size() == 2);  // e^-1 = 0.37 < 0.5: only the largest stays
    EXPECT(d.tok.size() == 1 && d.tok[0] == 0 && std::fabs(d.p[0] - 1.0) < 1e-12);
    s.min_p = 0.3f;
    EXPECT(server::make_dist(row, 4, s).tok.size() == 2);
    s.min_p = 0;
    EXPECT(server::make_dist(row, 4, s).tok.size() == 4);
}

void test_unset_request_is_the_plain_path() {
    EXPECT(!server::Sampling{}.shaped());
    server::Sampling s;
    s.min_p = 0.1f;
    EXPECT(!s.shaped());  // min_p works inside the distribution, no row is copied
    s.repetition_penalty = 1.1f;
    EXPECT(s.shaped());
}

void test_greedy_with_drafts_equals_the_reference(const std::string& gguf) {
    const server::Sampling s = [] {
        server::Sampling x = shaped_sampling();
        x.temperature = 0;
        return x;
    }();
    const std::vector<int32_t> want = reference_greedy(s, 40);
    // The penalties change the argmax, otherwise the test would not show a thing
    server::Sampling plain;
    EXPECT(reference_greedy(plain, 40) != want);
    for (const Drafter d : {Drafter::close, Drafter::opposite}) {
        Rig rig(gguf, d);
        EXPECT(rig.run(s, 40) == want);
        EXPECT(rig.be.max_width() > 2);  // drafts were verified, the test is not about single tokens
        // Nothing set: the old path (parallel scan, no copy of a row) gives the plain reference
        server::Sampling none;
        EXPECT(rig.run(none, 40) == reference_greedy(none, 40));
    }
}

// Joint frequency of the first two tokens and of the third, against the enumeration of the reference
void test_sampled_distribution_with_drafts(const std::string& gguf) {
    const server::Sampling s = shaped_sampling();
    std::map<std::pair<int32_t, int32_t>, double> want12;
    std::map<int32_t, double> want3;
    const server::Dist d1 = reference_dist(s, {}, prompt_tokens().back());
    for (size_t i = 0; i < d1.tok.size(); i++) {
        const server::Dist d2 = reference_dist(s, {d1.tok[i]}, d1.tok[i]);
        for (size_t j = 0; j < d2.tok.size(); j++) {
            want12[{d1.tok[i], d2.tok[j]}] += d1.p[i] * d2.p[j];
            const server::Dist d3 = reference_dist(s, {d1.tok[i], d2.tok[j]}, d2.tok[j]);
            for (size_t k = 0; k < d3.tok.size(); k++) want3[d3.tok[k]] += d1.p[i] * d2.p[j] * d3.p[k];
        }
    }
    constexpr int kRuns = 12000;
    for (const Drafter d : {Drafter::close, Drafter::opposite}) {
        Rig rig(gguf, d);
        std::map<std::pair<int32_t, int32_t>, int> got12;
        std::map<int32_t, int> got3;
        for (int r = 0; r < kRuns; r++) {
            server::Sampling run = s;
            run.seed = (uint64_t)r + 1;
            const std::vector<int32_t> out = rig.run(run, 3);
            EXPECT(out.size() == 3);
            got12[{out[0], out[1]}]++, got3[out[2]]++;
        }
        // Five standard deviations of a binomial count, plus a little for the smallest bins
        auto close = [&](double p, int got) {
            const double e = p * kRuns;
            return std::fabs(got - e) <= 5.0 * std::sqrt(e * (1 - p)) + 3.0;
        };
        for (const auto& [k, p] : want12) EXPECT(close(p, got12[k]));
        for (const auto& [k, n] : got12) EXPECT(want12.contains(k));  // never a token the reference cannot draw
        for (const auto& [k, p] : want3) EXPECT(close(p, got3[k]));
        EXPECT(rig.be.max_width() > 2);
    }
}

}  // namespace

int main() {
    // Always draft 4 tokens: the cost model would stop a chain of proposals this poor, and nothing would be verified
    tona::test::set_env("TONA_DRAFT_WIDTH", "4");
    return tona::test::run("sampling_shaped", [] {
        tona::test::TempDir dir("sampling-shaped");
        const auto p = dir.path() / "tiny.gguf";
        write_tiny_vocab(p);
        test_shape_arithmetic();
        test_dense_and_sparse_prompt_penalty_agree();
        test_min_p_cuts_by_the_largest_probability();
        test_unset_request_is_the_plain_path();
        test_greedy_with_drafts_equals_the_reference(p.string());
        test_sampled_distribution_with_drafts(p.string());
    });
}
