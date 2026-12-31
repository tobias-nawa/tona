// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Issue #1644: the checkpoint file written over many calls (Generator::pieces_pump, cache/pieces_job.h) goes on between
// passes, has the bytes of the whole snapshot, and ends with no file when anything changes under it.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <thread>

#include "models/model_registry.h"
#include "server/tests/prompt_cache/pieces_fixture.h"

using tona::test::RecoveryBackend;
using namespace tona::server;
using namespace pieces_fixture;

namespace {

// Another stream or a queued request (Generator::set_others_wait): the write does not start; one that arrives between
// two pieces leaves the job open, it goes on one piece per pass with decode passes between them, and the file has the
// bytes of the whole snapshot of the prompt (the rows below the restore point do not change)
void test_job_goes_on_between_passes(const fs::path& base, const Env& e) {
    const JobEnv je(base, "others");
    const fs::path& dir = je.dir;
    const auto prompt = prompt_of(3000);
    RecoveryBackend be(tona::test::lc::VOCAB, 4096);
    be.enable_pieces();
    Generator gen(e.model, be, nullptr, e.tok, e.chat);
    gen.set_slice_clock(unmeasured_clock());
    gen.set_others_wait([] { return true; });  // a stream decodes: not even the first piece
    gen.prefill_warm(prompt, [] { return false; });
    gen.flush_disk();
    EXPECT(be.row_reads() == 0 && !gen.pieces_open() && count_ext(dir, ".bin") == 0 && count_ext(dir, ".tmp") == 0);
    const int before = be.row_reads();
    gen.set_others_wait([&] { return be.row_reads() >= before + 2; });  // a request arrives after the second piece
    gen.prefill_warm(prompt, [] { return false; });
    EXPECT(be.row_reads() >= before + 2 && gen.pieces_open() && count_ext(dir, ".tmp") == 1 &&
           count_ext(dir, ".bin") == 0);
    for (int i = 0; i < 100000 && gen.pieces_open(); ++i) {
        const int reads = be.row_reads();
        decode_pass(be);
        gen.pieces_pump(false);
        EXPECT(be.row_reads() <= reads + 1);  // one piece per pass
    }
    gen.flush_disk();
    EXPECT(!gen.pieces_open() && gen.on_disk() == 1 && count_ext(dir, ".tmp") == 0);
    EXPECT(file_equals_whole(dir, base / "others-whole.bin", prompt));
}

// A generator whose warm-up of a 3000-token prompt left its job open after the first piece
struct OpenJob {
    JobEnv je;
    RecoveryBackend be;
    std::unique_ptr<Generator> gen;
    OpenJob(const fs::path& base, const char* name, const Env& e) : je(base, name), be(tona::test::lc::VOCAB, 4096) {
        be.enable_pieces();
        gen = std::make_unique<Generator>(e.model, be, nullptr, e.tok, e.chat);
        gen->set_slice_clock(unmeasured_clock());
        gen->set_others_wait([this] { return be.row_reads() >= 1; });
        gen->prefill_warm(prompt_of(3000), [] { return false; });
        EXPECT(gen->pieces_open() && count_ext(je.dir, ".tmp") == 1);
    }
    // The job is gone and left no file, nothing on disk
    bool ended() const {
        gen->flush_disk();
        return !gen->pieces_open() && count_ext(je.dir, ".tmp") == 0 && count_ext(je.dir, ".bin") == 0 &&
               gen->on_disk() == 0;
    }
};

// Reset, then the same tokens again: valid rows, but not the restore point of the job
void test_end_by_reset_and_same_prompt(const fs::path& base, const Env& e) {
    OpenJob o(base, "end-reset", e);
    const auto prompt = prompt_of(3000);
    o.gen->discard_running();
    EXPECT(o.ended());
    o.be.prefill(prompt.data(), static_cast<int>(prompt.size()), nullptr);
    o.gen->pieces_pump(true);
    EXPECT(o.ended());
}

// A request that is stopped inside its prefill (the client left): the chunks done stay in the slot, the engine recovers
// the slot, and the job of the restore point ends with no half file
void test_end_by_aborted_prefill(const fs::path& base, const Env& e) {
    OpenJob o(base, "end-abort", e);
    auto longer = prompt_of(3000);
    longer.insert(longer.end(), 640, 12);
    int asked = 0;
    o.be.set_prefill_abort([&] { return ++asked >= 3; });  // the third chunk boundary of the call
    bool stopped = false;
    try {
        o.gen->prefill(longer);
    } catch (const tona::backend::PrefillAborted&) {
        stopped = true;
    }
    o.be.set_prefill_abort({});
    EXPECT(stopped && (size_t)o.be.pos() < longer.size());
    o.gen->recover();
    EXPECT(o.ended());
}

// A warm-up that is stopped inside a call keeps its chunks: the job stays valid only while the slot still holds the
// rows it writes, so a restore point never lies beyond the position, and the file is finished or gone, never half
void test_warmup_abort_keeps_the_restore_point_inside_pos(const fs::path& base, const Env& e) {
    OpenJob o(base, "abort-warm", e);
    auto longer = prompt_of(3000);
    longer.insert(longer.end(), 640, 12);
    int asked = 0;
    o.gen->set_others_wait([] { return true; });  // a stream decodes: no new piece until the pump below
    const PrefillInfo info = o.gen->prefill_warm(longer, [&] { return ++asked >= 3; });
    EXPECT(info.aborted);
    const auto head = prompt_of(3000);
    if (o.gen->pieces_open())
        EXPECT(o.be.tokens().size() >= head.size() && std::equal(head.begin(), head.end(), o.be.tokens().begin()));
    o.gen->set_others_wait(nullptr);
    for (int i = 0; i < 100000 && o.gen->pieces_open(); ++i) o.gen->pieces_pump(false);
    o.gen->flush_disk();
    EXPECT(!o.gen->pieces_open() && count_ext(o.je.dir, ".tmp") == 0);
}

// Another prompt on the slot replaces the restore point
void test_end_by_other_prompt(const fs::path& base, const Env& e) {
    OpenJob o(base, "end-other", e);
    o.gen->set_others_wait([] { return true; });  // the prefill starts no file of its own
    auto other = prompt_of(3500);
    other[0] = 99;
    o.gen->prefill(other);
    o.gen->set_others_wait(nullptr);
    o.gen->pieces_pump(true);
    EXPECT(!o.gen->pieces_open() && count_ext(o.je.dir, ".tmp") == 0);
}

void test_end_by_recovery(const fs::path& base, const Env& e) {
    OpenJob o(base, "end-recover", e);
    o.gen->recover();
    EXPECT(o.ended());
}

// The backend's tokens are not the job's: a rewind that no hook knows about
void test_end_by_foreign_tokens(const fs::path& base, const Env& e) {
    OpenJob o(base, "end-tokens", e);
    o.be.reset();
    o.gen->pieces_pump(true);
    EXPECT(o.ended());
}

// Free RAM falls under the floor while the job waits
void test_end_by_low_ram(const fs::path& base, const Env& e) {
    OpenJob o(base, "end-ram", e);
    const EnvVar low("TONA_TEST_FREE_RAM_GB", "0.01");
    o.gen->pieces_pump(true);
    EXPECT(o.ended());
}

// The generator goes away with the job open: no half file
void test_end_by_destruction(const fs::path& base, const Env& e) {
    OpenJob o(base, "end-destroy", e);
    o.gen.reset();
    EXPECT(count_ext(o.je.dir, ".tmp") == 0 && count_ext(o.je.dir, ".bin") == 0);
}

// The same conversation goes on and saves a longer restore point while the job is open: the rows below the job's
// position are the same, so the file is finished, with the bytes of the whole snapshot of the shorter prompt
void test_job_survives_a_longer_snapshot(const fs::path& base, const Env& e) {
    OpenJob o(base, "survive", e);
    auto longer = prompt_of(3000);
    longer.insert(longer.end(), 200, 12);
    o.gen->prefill(longer);
    EXPECT(o.gen->pieces_open());
    for (int i = 0; i < 100000 && o.gen->pieces_open(); ++i) o.gen->pieces_pump(false);
    o.gen->flush_disk();
    EXPECT(!o.gen->pieces_open() && count_ext(o.je.dir, ".tmp") == 0);
    EXPECT(file_equals_whole(o.je.dir, base / "survive-whole.bin", prompt_of(3000)));
}

// A file larger than the free RAM is restored from its mapping: the slot gets the same rows as from a whole load, a
// shortened file is refused before anything is mapped, and nothing stays mapped or half restored
void test_mapped_load_equals_whole_load(const fs::path& base, const Env& e) {
    const JobEnv je(base, "mapped");
    const auto prompt = prompt_of(3000);
    {
        RecoveryBackend be(tona::test::lc::VOCAB, 8192);
        be.enable_pieces();
        Generator gen(e.model, be, nullptr, e.tok, e.chat);
        gen.set_slice_clock(unmeasured_clock());
        gen.prefill_warm(prompt, [] { return false; });
        gen.flush_disk();
        EXPECT(gen.on_disk() == 1);
    }
    auto longer = prompt;
    longer.insert(longer.end(), 50, 12);
    const auto restore = [&](const char* free_gb, std::vector<uint8_t>& kv) {
        const EnvVar free_ram("TONA_TEST_FREE_RAM_GB", free_gb);
        RecoveryBackend be(tona::test::lc::VOCAB, 8192);
        be.enable_pieces();
        Generator gen(e.model, be, nullptr, e.tok, e.chat);
        gen.set_slice_clock(unmeasured_clock());
        const PrefillInfo info = gen.prefill(longer);
        kv = be.restored_kv();
        return info.reused;
    };
    std::vector<uint8_t> whole, mapped;
    EXPECT(restore("1000", whole) == prompt.size() && whole.size() == prompt.size() * 256);
    // Room for the copied parts (about 14 KB) above the floor, not for the 768 KB file
    const std::string tight = std::to_string(tona::backend::transient_floor_gb() + 0.0002);
    EXPECT(restore(tight.c_str(), mapped) == prompt.size());
    EXPECT(!mapped.empty() && mapped == whole);
    for (const auto& f : fs::directory_iterator(je.dir))
        if (f.path().extension() == ".bin") fs::resize_file(f.path(), fs::file_size(f.path()) - 1);
    std::vector<uint8_t> none;
    EXPECT(restore(tight.c_str(), none) == 0 && none.empty());
}

// Big snapshot buffers come straight from the system: writable to the last byte, zero before the first write (nothing
// of an older chat), back to the system on destruction, and a small one is a plain block
void test_big_buffers_are_fresh_pages() {
    const size_t before = tona::backend::fresh_bytes_touched();
    tona::backend::Bytes big(3 * tona::backend::fresh_block_bytes() + 17);
    EXPECT(tona::backend::fresh_bytes_touched() == before + big.size());  // fresh: touched once, in full
    bool zero = true;
    for (size_t i = 0; i < big.size(); i += 4096) zero = zero && big[i] == 0;
    EXPECT(zero && big.back() == 0);
    for (size_t i = 0; i < big.size(); i += 4096) big[i] = static_cast<uint8_t>(i >> 12);
    big.back() = 7;
    tona::backend::Bytes other;
    other.swap(big);
    EXPECT(big.empty() && other.back() == 7 && other[4096] == 1);
    const size_t after = tona::backend::fresh_bytes_touched();
    tona::backend::Bytes small(100);
    EXPECT(small.size() == 100 && tona::backend::fresh_bytes_touched() == after);  // not fresh: no touch
}

// The job's own limits: busy time over the budget ends it with its reason, pauses between pieces never do, and a piece
// that cannot be read ends it with no file
void test_job_limits_and_read_failure(const fs::path& base) {
    const fs::path dir = base / "job-limits";
    fs::create_directories(dir);
    const auto h = make_snap();
    DiskCacheWriter writer;
    writer.start(dir.string(), 7, 1.0, {});
    int reads = 0;
    const auto spec = [&](double budget_s, bool fail) {
        PiecesJob::Spec s{writer, 7, {}, tona::backend::HostSnap{}, pieces_of(h, 64, &reads), 0};
        s.head = h, s.head.kv.clear();
        s.kv.budget_s = budget_s;
        if (fail)
            s.kv.rows = [](size_t, size_t, size_t, uint8_t*) -> const uint8_t* { throw std::runtime_error("read"); };
        return s;
    };
    {  // a disk that is too slow: the budget is below any busy time
        auto j = PiecesJob::open(spec(1e-12, false));
        EXPECT(j && j->step() == PiecesJob::Step::Dropped && !j->why().empty());
        j.reset();
        EXPECT(count_ext(dir, ".bin") == 0 && count_ext(dir, ".tmp") == 0 && writer.count() == 0);
    }
    {
        auto j = PiecesJob::open(spec(60.0, true));
        EXPECT(j && j->step() == PiecesJob::Step::Dropped);
        EXPECT(count_ext(dir, ".bin") == 0 && count_ext(dir, ".tmp") == 0 && writer.count() == 0);
    }
    // slow pauses between the pieces, a fast disk: the file is written
    auto j = PiecesJob::open(spec(60.0, false));
    int steps = 0;
    while (j && j->step() == PiecesJob::Step::More)
        if (++steps <= 5) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT(steps > 1 && count_ext(dir, ".bin") == 1 && count_ext(dir, ".tmp") == 0 && writer.count() == 1);
}

// Three requests with the same long start, the stash never fits: the second computes the start and writes a file of
// it, the third takes it from the SSD without a restart (the first request has nothing to share yet)
void test_third_request_reuses_the_file(const fs::path& base, const Env& e) {
    const JobEnv je(base, "reuse");
    RecoveryBackend be(tona::test::lc::VOCAB, 8192);
    be.enable_pieces();
    Generator gen(e.model, be, nullptr, e.tok, e.chat);
    gen.set_slice_clock(unmeasured_clock());
    const auto request = [&](int tail) {
        auto p = prompt_of(3000);
        for (int i = 0; i < 300; ++i) p.push_back(20 + (tail * 7 + i) % 13);
        const PrefillInfo info = gen.prefill(p);
        gen.flush_disk();
        return info;
    };
    (void)request(1);
    (void)request(2);
    auto unrelated = prompt_of(3400);  // replaces the restore point of the slot
    for (auto& t : unrelated) t = 40 + t % 5;
    gen.prefill(unrelated);
    gen.flush_disk();
    const PrefillInfo third = request(3);
    EXPECT(third.reused >= 2900 && third.disk_ms > 0.0);
}

// The load side: no room for the whole file, or a disk slower than computing, is not an error. The prompt is computed.
void test_load_refused_falls_back_to_computing(const fs::path& base, const Env& e) {
    const JobEnv je(base, "refuse");
    RecoveryBackend be(tona::test::lc::VOCAB, 8192);
    be.enable_pieces();
    Generator gen(e.model, be, nullptr, e.tok, e.chat);
    gen.set_slice_clock(unmeasured_clock());
    const auto request = [&](int tail) {
        auto p = prompt_of(3000);
        for (int i = 0; i < 300; ++i) p.push_back(20 + (tail * 7 + i) % 13);
        const PrefillInfo info = gen.prefill(p);
        gen.flush_disk();
        return info;
    };
    (void)request(1), (void)request(2);
    auto unrelated = prompt_of(3400);
    for (auto& t : unrelated) t = 40 + t % 5;
    gen.prefill(unrelated);
    gen.flush_disk();
    const EnvVar low("TONA_TEST_FREE_RAM_GB",
                     "0.00001");  // 10 KB: less than the tokens and logits a mapped load copies
    const PrefillInfo third = request(3);
    EXPECT(third.reused == 0 && third.disk_ms == 0.0 && third.computed == 3300);
}

// load_pays: unknown rates say yes, a slow disk says no, a fast one yes
void test_load_pays_formula() {
    CheckpointPolicy p;
    EXPECT(p.load_pays(1e12, 10));      // nothing measured
    p.observe_prefill(10000, 1.0);      // 10000 tokens/s
    p.observe_disk(1e9, 1.0, true);     // 1 GB/s
    EXPECT(p.load_pays(1e9, 20000));    // 1 s against 2 s
    EXPECT(!p.load_pays(1e9, 5000));    // 1 s against 0.5 s
    p.observe_disk(1e9, 100.0, false);  // a write after a read does not replace the measured read rate
    EXPECT(p.load_pays(1e9, 20000));
}

}  // namespace

int main() {
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "100");
    return tona::test::run("test_pieces_job", [] {
        const tona::test::TempDir tmp("pieces-job");
        const EnvVar plenty_of_ram("TONA_TEST_FREE_RAM_GB", kPlentyOfRamGb);
        const std::string model_path = tona::test::lc::write_tiny_bolt(tmp, "tiny.gguf");
        const auto model = tona::load_model(model_path);
        const tona::Tokenizer tok(model->gguf());
        const Env env{*model, tok, tona::server::chat_format(model->chat_family())};
        test_job_goes_on_between_passes(tmp.path(), env);
        test_end_by_reset_and_same_prompt(tmp.path(), env);
        test_end_by_other_prompt(tmp.path(), env);
        test_end_by_aborted_prefill(tmp.path(), env);
        test_warmup_abort_keeps_the_restore_point_inside_pos(tmp.path(), env);
        test_end_by_recovery(tmp.path(), env);
        test_end_by_foreign_tokens(tmp.path(), env);
        test_end_by_low_ram(tmp.path(), env);
        test_end_by_destruction(tmp.path(), env);
        test_job_survives_a_longer_snapshot(tmp.path(), env);
        test_mapped_load_equals_whole_load(tmp.path(), env);
        test_big_buffers_are_fresh_pages();
        test_third_request_reuses_the_file(tmp.path(), env);
        test_load_refused_falls_back_to_computing(tmp.path(), env);
        test_load_pays_formula();
        test_job_limits_and_read_failure(tmp.path());
    });
}
