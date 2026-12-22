// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Regression tests for Issue #943: disk checkpoint load failure recovery and pinned stash_current exact match.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/scheduler/prefill_interleave.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using tona::backend::HostSnap;
using namespace tona::server;
namespace fs = std::filesystem;

namespace {

struct EnvGuard {
    std::string key, old_val;
    bool had = false;
    EnvGuard(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) had = true, old_val = cur;
        if (v)
            tona::test::set_env(k, v);
        else
            tona::test::unset_env(k);
    }
    ~EnvGuard() {
        if (had)
            tona::test::set_env(key.c_str(), old_val.c_str());
        else
            tona::test::unset_env(key.c_str());
    }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;
};

class RecoveryBackend final : public tona::backend::Backend {
public:
    RecoveryBackend(uint32_t vocab, int64_t max_ctx) : vocab_(vocab), max_ctx_(max_ctx) {}

    tona::backend::Info info() const override { return {"mock-recovery"}; }
    const tona::backend::Stats& stats() const override { return stats_; }
    const float* forward(const int32_t* tok, int nb) override {
        pending_.assign(tok, tok + nb);
        logits_.assign(static_cast<size_t>(nb) * vocab_, -2.0f);
        for (int i = 0; i < nb; ++i) logits_[static_cast<size_t>(i) * vocab_ + 1] = 4.0f;
        return logits_.data();
    }
    const float* forward_multi(const int*, const int*, int, const int32_t*) override {
        throw std::runtime_error("unused");
    }
    void commit(int m) override {
        for (int i = 0; i < m; ++i) tokens_.push_back(pending_[static_cast<size_t>(i)]);
        pending_.clear();
    }
    void prefill(const int32_t* tok, int n, std::vector<float>*) override {
        tokens_.insert(tokens_.end(), tok, tok + n);
    }
    int prefill_chunk() const override { return 64; }
    void reset() override { tokens_.clear(), snap_tokens_.clear(), has_saved_ = false; }
    int64_t pos() const override { return static_cast<int64_t>(tokens_.size()); }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return tokens_; }
    void save_state() override { snap_tokens_ = tokens_, has_saved_ = true; }
    void load_state() override { tokens_ = snap_tokens_; }
    bool has_state() const override { return has_saved_; }
    const std::vector<int32_t>& snap_tokens() const override { return snap_tokens_; }
    const std::vector<int32_t>& snap_tokens_of(int) const override { return snap_tokens_; }
    void stash(HostSnap& out) const override {
        out = {};
        out.tokens = snap_tokens_;
        out.pos = static_cast<int64_t>(snap_tokens_.size());
        out.state.assign(64, 1);
        out.kv.assign(snap_tokens_.size() * 256, 2);
    }
    size_t stash_bytes() const override { return has_saved_ ? 64 + snap_tokens_.size() * 256 : 0; }
    void unstash(const HostSnap& in) override {
        tokens_ = snap_tokens_ = in.tokens;
        has_saved_ = true;
        unstash_count_++;
    }
    bool snap_fits(const HostSnap& in) const override {
        return in.pos >= 0 && in.pos <= max_ctx_ && in.state.size() == 64 &&
               in.kv.size() == static_cast<size_t>(in.pos) * 256;
    }
    size_t state_bytes() const override { return 64; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return 256; }
    int unstash_count() const { return unstash_count_; }

private:
    uint32_t vocab_;
    int64_t max_ctx_;
    std::vector<int32_t> tokens_, pending_, snap_tokens_;
    std::vector<float> logits_;
    tona::backend::Stats stats_;
    bool has_saved_ = false;
    int unstash_count_ = 0;
};

std::vector<int32_t> make_prompt(size_t n, int32_t base_tok) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = base_tok + static_cast<int32_t>((i * 5) % 4);
    return out;
}

fs::path find_only_bin(const fs::path& dir) {
    fs::path found;
    int count = 0;
    for (const auto& f : fs::directory_iterator(dir)) {
        if (f.path().extension() == ".bin") found = f.path(), count++;
    }
    EXPECT(count == 1);
    return found;
}

fs::path seed_disk_checkpoint(const fs::path& cache_dir, const tona::ModelBase& model, const tona::Tokenizer& tok,
                              const tona::server::ChatFormat& chat, const std::vector<int32_t>& prompt) {
    fs::create_directories(cache_dir);
    const std::string dir_str = cache_dir.string();
    const EnvGuard g_res("TONA_TEST_STASH_RESERVE_GB", "0");
    const EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0.01");
    const EnvGuard g_disk("TONA_PROMPT_CACHE", dir_str.c_str());
    RecoveryBackend be(tona::test::lc::VOCAB, 4096);
    Generator gen(model, be, nullptr, tok, chat);
    gen.prefill_warm(prompt, [] { return false; });
    gen.flush_disk();
    EXPECT(gen.on_disk() == 1);
    return find_only_bin(cache_dir);
}

void corrupt_file(const fs::path& p) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out << "corrupt";
}

// Populates stash_ = [p_a, p_b] so find_source(p_query) picks src.pick == 2, src.stash == 1.
// A longer corrupt on-disk checkpoint triggers make_room_for eviction of p_a (shifting p_b to index 0)
// and then fails disk_read. Prefill must fall back to p_b without OOB access or corrupt-file leak.
void test_disk_load_failure_index_shift(const fs::path& base, const tona::ModelBase& model, const tona::Tokenizer& tok,
                                        const tona::server::ChatFormat& chat) {
    const auto p_a = make_prompt(1200, 1);
    const auto p_b = make_prompt(1200, 10);
    const auto p_c = make_prompt(1200, 20);
    auto p_b_ext = p_b;
    for (int i = 0; i < 100; ++i) p_b_ext.push_back(11);
    auto p_query = p_b_ext;
    for (int i = 0; i < 20; ++i) p_query.push_back(12);

    const fs::path cache_dir = base / "disk-shift";
    const fs::path bin_path = seed_disk_checkpoint(cache_dir, model, tok, chat, p_b_ext);

    const std::string dir_str = cache_dir.string();
    const EnvGuard g_res("TONA_TEST_STASH_RESERVE_GB", "0");
    // Budget fits two 1200-token snapshots (~616 KB) but evicts one when make_room_for adds ~307 KB.
    const EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0.00075");
    const EnvGuard g_disk("TONA_PROMPT_CACHE", dir_str.c_str());

    RecoveryBackend be(tona::test::lc::VOCAB, 4096);
    Generator gen(model, be, nullptr, tok, chat);
    EXPECT(gen.on_disk() == 1);
    corrupt_file(bin_path);

    gen.prefill(p_a);
    gen.prefill(p_b);
    gen.prefill(p_c);
    EXPECT(gen.stashed() == 2);

    const PrefillInfo info = gen.prefill(p_query);
    EXPECT(info.disk_ms == 0.0);
    EXPECT(info.reused == p_b.size());
    EXPECT(info.computed == p_query.size() - p_b.size());
    EXPECT(be.tokens() == p_query);
    EXPECT(!fs::exists(bin_path));
    EXPECT(gen.on_disk() == 0);
}

// Populates stash_ = [p_b, p_d] where p_b is oldest (index 0) and p_d is longer than p_query.
// Without pinning keep_ before make_room_for, p_b is evicted and p_d shifts to index 0, causing
// wrong-session unstash and size_t underflow in begin_prefill.
void test_disk_load_failure_pins_oldest_stash_in_begin_prefill(const fs::path& base, const tona::ModelBase& model,
                                                               const tona::Tokenizer& tok,
                                                               const tona::server::ChatFormat& chat) {
    const auto p_b = make_prompt(1200, 10);
    const auto p_d = make_prompt(1500, 30);
    const auto p_c = make_prompt(1200, 20);
    auto p_b_ext = p_b;
    for (int i = 0; i < 100; ++i) p_b_ext.push_back(11);
    auto p_query = p_b_ext;
    for (int i = 0; i < 20; ++i) p_query.push_back(12);

    const fs::path cache_dir = base / "disk-pin-oldest";
    const fs::path bin_path = seed_disk_checkpoint(cache_dir, model, tok, chat, p_b_ext);

    const std::string dir_str = cache_dir.string();
    const EnvGuard g_res("TONA_TEST_STASH_RESERVE_GB", "0");
    // Budget fits p_b + p_d (~693 KB) but evicts one when make_room_for adds ~307 KB.
    const EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0.00075");
    const EnvGuard g_disk("TONA_PROMPT_CACHE", dir_str.c_str());

    RecoveryBackend be(tona::test::lc::VOCAB, 4096);
    Generator gen(model, be, nullptr, tok, chat);
    EXPECT(gen.on_disk() == 1);
    corrupt_file(bin_path);

    gen.prefill(p_b);
    gen.prefill(p_d);
    gen.prefill(p_c);
    EXPECT(gen.stashed() == 2);

    PrefillSession sess = gen.begin_prefill(p_query, {});
    EXPECT(sess.info.disk_ms == 0.0);
    EXPECT(sess.info.reused == p_b.size());
    EXPECT(sess.tokens_computed_total == p_query.size() - p_b.size());
    EXPECT(be.tokens() == p_b);
    EXPECT(!fs::exists(bin_path));
    EXPECT(gen.on_disk() == 0);

    while (!sess.done()) gen.step_prefill(sess, 1000.0);
    EXPECT(be.tokens() == p_query);
}

// Places prompt P in RAM stash with valid logits, then sets the active slot to snap_tokens() == P with empty
// snap_logits() via park_stream/resume_stream. Prefilling exact prompt P picks the stashed entry, pins keep_,
// and calls stash_current() which hits s.tokens() == P; keep_ must stay intact so restore_chosen finds it.
void test_pinned_stash_current_exact_match(const tona::ModelBase& model, const tona::Tokenizer& tok,
                                           const tona::server::ChatFormat& chat) {
    const EnvGuard g_res("TONA_TEST_STASH_RESERVE_GB", "0");
    const EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0.01");

    RecoveryBackend be(tona::test::lc::VOCAB, 4096);
    Generator gen(model, be, nullptr, tok, chat);

    const auto prompt_p = make_prompt(1200, 1);
    const auto prompt_q = make_prompt(1200, 10);

    // Park a snapshot of prompt_p before stashing prompt_p with valid logits in RAM.
    gen.prefill(prompt_p);
    auto stream = gen.begin(4, [](int32_t) { return true; });
    ParkedSnap parked;
    EXPECT(gen.park_stream(*stream, parked));

    gen.prefill(prompt_p);
    gen.prefill(prompt_q);
    EXPECT(gen.stashed() == 1);

    // Resume restores snap_tokens() == prompt_p while clearing snap_logits() on the active slot.
    EXPECT(gen.resume_stream(*stream, parked, {}));
    EXPECT(be.has_state() && be.snap_tokens() == prompt_p);

    const int before = be.unstash_count();
    const PrefillInfo info = gen.prefill(prompt_p);
    EXPECT(info.slot == 1);
    EXPECT(info.reused == prompt_p.size());
    EXPECT(info.computed == 0);
    EXPECT(be.unstash_count() == before + 1);
    EXPECT(be.tokens() == prompt_p);

    int32_t got_tok = -1;
    gen.generate(1, [&](int32_t id) {
        got_tok = id;
        return false;
    });
    EXPECT(got_tok == 1);
}

void touch(const fs::path& p) { std::ofstream(p, std::ios::binary) << "x"; }

// Two models share one cache folder: starting this one must sweep only its own *.tmp and *.park leftovers, not the
// in-flight checkpoint write or parked stream of the other (other fingerprint)
void test_scan_keeps_foreign_tmp_and_park(const fs::path& base, const tona::ModelBase& model,
                                          const tona::Tokenizer& tok, const tona::server::ChatFormat& chat) {
    const fs::path cache_dir = base / "disk-foreign";
    const std::string fp =
        seed_disk_checkpoint(cache_dir, model, tok, chat, make_prompt(1200, 1)).filename().string().substr(0, 16);
    const std::string other = fp == "0123456789abcdef" ? "fedcba9876543210" : "0123456789abcdef";
    const fs::path foreign_tmp = cache_dir / (other + "-1.bin.tmp"),
                   foreign_park = cache_dir / ("park-" + other + "-1.park");
    const fs::path own_tmp = cache_dir / (fp + "-2.bin.tmp"), own_park = cache_dir / ("park-" + fp + "-1.park");
    for (const fs::path& f : {foreign_tmp, foreign_park, own_tmp, own_park}) touch(f);

    const std::string dir_str = cache_dir.string();
    const EnvGuard g_res("TONA_TEST_STASH_RESERVE_GB", "0");
    const EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0.01");
    const EnvGuard g_disk("TONA_PROMPT_CACHE", dir_str.c_str());
    RecoveryBackend be(tona::test::lc::VOCAB, 4096);
    Generator gen(model, be, nullptr, tok, chat);
    EXPECT(gen.on_disk() == 1);
    EXPECT(fs::exists(foreign_tmp) && fs::exists(foreign_park));
    EXPECT(!fs::exists(own_tmp) && !fs::exists(own_park));
}

// Same virtual ids, different pixels: the ids are a 30-bit hash prefix, so a client can forge them. The first image
// carries digest `seed`; `begin` is the index of its first row.
constexpr size_t kImgHead = 1200;
constexpr int kImgRows = 8;

tona::backend::ImageTag image_tag(uint8_t seed) {
    tona::backend::ImageTag t;
    t.begin = kImgHead + 1, t.rows = kImgRows, t.px_w = 28, t.px_h = 28;
    t.hash[0] = seed;
    return t;
}

std::vector<int32_t> image_prompt(size_t tail) {
    auto p = make_prompt(kImgHead, 1);
    p.push_back(7);  // image start
    for (int k = 0; k < kImgRows; ++k) p.push_back(tona::backend::kVirtualIdBase + 100 + k);
    p.push_back(8);  // image end
    for (size_t i = 0; i < tail; ++i) p.push_back(10 + static_cast<int32_t>(i % 3));
    return p;
}

// A RAM stash made from the forged image is not reused for the genuine one, but is for an identical image
void test_image_digest_ram_stash(const tona::ModelBase& model, const tona::Tokenizer& tok,
                                 const tona::server::ChatFormat& chat) {
    const EnvGuard g_res("TONA_TEST_STASH_RESERVE_GB", "0");
    const EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0.01");
    const auto forged = image_tag(1), genuine = image_tag(2);
    const auto p = image_prompt(100), p_next = image_prompt(120);
    for (const auto& asked : {genuine, forged}) {
        RecoveryBackend be(tona::test::lc::VOCAB, 4096);
        Generator gen(model, be, nullptr, tok, chat);
        gen.set_prompt_images({forged});
        gen.prefill(p);
        gen.set_prompt_images({});
        gen.prefill(make_prompt(1200, 20));  // moves the forged conversation into the stash
        EXPECT(gen.stashed() == 1);

        const bool same = asked == forged;
        // The estimate the scheduler uses and the real prefill agree
        EXPECT(gen.estimated_new_tokens(p_next, {}, {asked}) == (same ? p_next.size() - p.size() : p_next.size()));
        gen.set_prompt_images({asked});
        const PrefillInfo info = gen.prefill(p_next);
        EXPECT(same ? info.reused == p.size() : info.reused == 0);
        EXPECT(be.tokens() == p_next);
        gen.set_prompt_images({});
    }
}

// The conversation still in its slot (running tokens and checkpoint of the last prompt) follows the same rule
void test_image_digest_slot(const tona::ModelBase& model, const tona::Tokenizer& tok,
                            const tona::server::ChatFormat& chat) {
    const EnvGuard g_res("TONA_TEST_STASH_RESERVE_GB", "0");
    const EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0.01");
    RecoveryBackend be(tona::test::lc::VOCAB, 4096);
    Generator gen(model, be, nullptr, tok, chat);
    const auto p = image_prompt(100), p_next = image_prompt(120);
    gen.set_prompt_images({image_tag(1)});
    gen.prefill(p);
    gen.set_prompt_images({image_tag(2)});
    EXPECT(gen.prefill(p_next).reused < kImgHead + 1);
    gen.set_prompt_images({image_tag(2)});
    EXPECT(gen.prefill(image_prompt(130)).reused == p_next.size());
    gen.set_prompt_images({});
}

// A parked stream comes back with the digests of its images
void test_image_digest_parked(const tona::ModelBase& model, const tona::Tokenizer& tok,
                              const tona::server::ChatFormat& chat) {
    const EnvGuard g_res("TONA_TEST_STASH_RESERVE_GB", "0");
    const EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0.01");
    RecoveryBackend be(tona::test::lc::VOCAB, 4096);
    Generator gen(model, be, nullptr, tok, chat);
    const auto p = image_prompt(100), p_next = image_prompt(120);
    gen.set_prompt_images({image_tag(1)});
    gen.prefill(p);
    gen.set_prompt_images({});
    auto stream = gen.begin(4, [](int32_t) { return true; });
    ParkedSnap parked;
    EXPECT(gen.park_stream(*stream, parked));
    EXPECT(parked.image_tags.size() == 1 && parked.image_tags[0] == image_tag(1));
    EXPECT(gen.resume_stream(*stream, parked, {}));
    gen.set_prompt_images({image_tag(2)});
    EXPECT(gen.prefill(p_next).reused < kImgHead + 1);
    gen.set_prompt_images({});
}

// An SSD checkpoint written for the forged image survives a restart with its digest and is not used for the genuine one
void test_image_digest_disk(const fs::path& base, const tona::ModelBase& model, const tona::Tokenizer& tok,
                            const tona::server::ChatFormat& chat) {
    const fs::path cache_dir = base / "disk-image";
    fs::create_directories(cache_dir);
    const std::string dir_str = cache_dir.string();
    const EnvGuard g_res("TONA_TEST_STASH_RESERVE_GB", "0");
    const EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0.01");
    const EnvGuard g_disk("TONA_PROMPT_CACHE", dir_str.c_str());
    const auto p = image_prompt(100), p_next = image_prompt(120);
    {
        RecoveryBackend be(tona::test::lc::VOCAB, 4096);
        Generator gen(model, be, nullptr, tok, chat);
        gen.set_prompt_images({image_tag(1)});
        gen.prefill_warm(p, [] { return false; });
        gen.flush_disk();
        EXPECT(gen.on_disk() == 1);
        gen.set_prompt_images({});
    }
    RecoveryBackend be(tona::test::lc::VOCAB, 4096);
    Generator gen(model, be, nullptr, tok, chat);
    EXPECT(gen.on_disk() == 1);
    gen.set_prompt_images({image_tag(2)});
    const PrefillInfo miss = gen.prefill(p_next);
    EXPECT(miss.disk_ms == 0.0 && miss.reused < kImgHead + 1);
    gen.set_prompt_images({});
    gen.discard_running();
    gen.set_prompt_images({image_tag(1)});
    const PrefillInfo hit = gen.prefill(image_prompt(130));
    EXPECT(hit.disk_ms > 0.0 && hit.reused == p.size());
    gen.set_prompt_images({});
}

}  // namespace

// Lookback hint: the prompt cache keeps a checkpoint just before the first message the next mask batch changes, so a
// request that diverges there continues from it. A newer hint of the session replaces the older one.
void test_hint_checkpoint(const tona::ModelBase& model, const tona::Tokenizer& tok,
                          const tona::server::ChatFormat& chat) {
    const EnvGuard g_res("TONA_TEST_STASH_RESERVE_GB", "0");
    const EnvGuard g_ram("TONA_PROMPT_RAM_GB", "1");
    const EnvGuard g_disk("TONA_PROMPT_CACHE", nullptr);
    RecoveryBackend be(tona::test::lc::VOCAB, 8192);
    Generator gen(model, be, nullptr, tok, chat);
    const auto p = make_prompt(3000, 1);
    const PrefillInfo first = gen.prefill(p, 1500);
    EXPECT(first.ckpt == 1500 - 16);
    EXPECT(!first.tail);
    auto changed = std::vector<int32_t>(p.begin(), p.begin() + 1500 - 16);
    for (const int32_t t : make_prompt(1600, 12)) changed.push_back(t);
    const PrefillInfo second = gen.prefill(changed, 2000);
    EXPECT(second.reused == 1500 - 16);
    const int before = gen.stashed();
    const PrefillInfo third = gen.prefill(changed, 0);
    EXPECT(third.reused == changed.size());
    EXPECT(gen.stashed() == before);
    const PrefillInfo none = gen.prefill(make_prompt(3000, 20), 3500);  // no hint inside a prompt of this size
    EXPECT(none.ckpt == 0);
}

// A Lookback summary job (idle time, one slot) interrupts the live conversation, which is stashed. At its end the
// engine drops its state: it is not stashed again when the next request arrives, where it would take RAM from the
// conversations.
void test_idle_job_leaves_no_stash(const tona::ModelBase& model, const tona::Tokenizer& tok,
                                   const tona::server::ChatFormat& chat) {
    const EnvGuard g_res("TONA_TEST_STASH_RESERVE_GB", "0");
    const EnvGuard g_ram("TONA_PROMPT_RAM_GB", "1");
    const EnvGuard g_disk("TONA_PROMPT_CACHE", nullptr);
    RecoveryBackend be(tona::test::lc::VOCAB, 8192);
    Generator gen(model, be, nullptr, tok, chat);
    const auto conversation = make_prompt(3000, 1);
    gen.prefill(conversation);
    gen.prefill(make_prompt(2500, 7));  // the summary prompt
    EXPECT(gen.stashed() == 1);
    gen.discard_running();  // Engine::finish of an idle job
    EXPECT(gen.prefill(conversation).reused == conversation.size());
    EXPECT(gen.stashed() == 1);
}

int main() {
    return tona::test::run("test_prompt_cache_recovery", [] {
        const tona::test::TempDir tmp("prompt-cache-recovery");
        const std::string model_path = tona::test::lc::write_tiny_bolt(tmp, "tiny.gguf");
        const auto model = tona::load_model(model_path);
        const tona::Tokenizer tok(model->gguf());
        const tona::server::ChatFormat& chat = tona::server::chat_format(model->chat_family());

        test_disk_load_failure_index_shift(tmp.path(), *model, tok, chat);
        test_disk_load_failure_pins_oldest_stash_in_begin_prefill(tmp.path(), *model, tok, chat);
        test_pinned_stash_current_exact_match(*model, tok, chat);
        test_scan_keeps_foreign_tmp_and_park(tmp.path(), *model, tok, chat);
        test_image_digest_ram_stash(*model, tok, chat);
        test_image_digest_slot(*model, tok, chat);
        test_image_digest_parked(*model, tok, chat);
        test_image_digest_disk(tmp.path(), *model, tok, chat);
        test_hint_checkpoint(*model, tok, chat);
        test_idle_job_leaves_no_stash(*model, tok, chat);
    });
}
