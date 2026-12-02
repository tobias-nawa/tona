// Generator::advance with PassCosts::serial_multi false (shared BMAX pass, reference) against true (one BMAX pass per
// slot, Metal, #5): verifies that serial_multi lets each slot plan its own draft width up to BMAX while keeping single-
// stream behavior and generated tokens identical.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "core/backend.h"
#include "gguf/gguf.h"
#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_base.h"
#include "server/generator.h"
#include "testing/fake_backend.h"
#include "testing/test_support.h"

namespace {

using namespace tona;
using tona::test::GgufWriter;

constexpr uint32_t VOCAB = tona::test::FAKE_VOCAB;
using tona::test::FakeBackend;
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
    MoeShape moe_shape() const override { return {}; }
    const MoeWeights& moe_weights(uint32_t) const override { return moe_; }
    T embedding_table() const override { return {}; }
    T lm_head() const override { return {}; }
    ChatFamily chat_family() const override { return ChatFamily::Qwen35; }
    MtpSource mtp_source() const override { return MtpSource::EmbeddedInModel; }
    void fingerprint(Hasher&) const override {}
    std::string describe() const override { return "fake"; }

private:
    MoeWeights moe_{};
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

struct RunOut {
    std::vector<std::vector<int32_t>> emitted;
    std::vector<std::vector<int>> calls;
};

RunOut run_streams(const std::string& gguf_path, int n_streams, int max_tok, bool serial_multi, double depth_ms = 0,
                   double reject_ms = 0) {
    FakeModel m(gguf_path);
    Tokenizer tok(m.gguf());
    FakeChat chat;
    FakeBackend be(serial_multi, depth_ms);
    be.costs().reject_ms = reject_ms;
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

// PassCosts::depth_ms: 0 leaves the planning as it was (the cases above), a positive value makes the tokens at deep
// positions cost more, so the shared pass drafts less; the tokens never depend on it
void test_depth_term(const std::string& gguf_path) {
    const RunOut flat = run_streams(gguf_path, 4, 40, false, 0);
    const RunOut deep = run_streams(gguf_path, 4, 40, false, 4000);
    EXPECT(flat.emitted == deep.emitted);
    const auto total = [](const RunOut& r) {
        int sum = 0;
        for (const auto& w : r.calls)
            for (int v : w) sum += v;
        return sum;
    };
    // fewer tokens per pass: the mean width (tokens over passes) falls, the number of passes rises
    EXPECT(total(deep) * (int)flat.calls.size() < total(flat) * (int)deep.calls.size());
    EXPECT(deep.calls.size() > flat.calls.size());
}

// PassCosts::reject_ms: a rollback that may happen costs time, so a draft that is likely to be rejected is worth less
// and the shared pass drafts less; 0 leaves the planning as it was
void test_reject_term(const std::string& gguf_path) {
    const RunOut flat = run_streams(gguf_path, 4, 40, false, 0, 0);
    const RunOut costly = run_streams(gguf_path, 4, 40, false, 0, 20000);
    EXPECT(flat.emitted == costly.emitted);
    const auto total = [](const RunOut& r) {
        int sum = 0;
        for (const auto& w : r.calls)
            for (int v : w) sum += v;
        return sum;
    };
    EXPECT(total(costly) * (int)flat.calls.size() < total(flat) * (int)costly.calls.size());
}

}  // namespace

int main() {
    return tona::test::run("generator_serial", [] {
        tona::test::TempDir dir("gen-serial");
        const auto p = dir.path() / "tiny.gguf";
        write_tiny_vocab(p);
        test_serial_vs_shared(p.string());
        test_depth_term(p.string());
        test_reject_term(p.string());
    });
}
