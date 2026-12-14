// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The scorer cache of the dynamic MTP rows: fingerprint of the head, rejection of a file of another head, of another
// rank and of a truncated one, no temporary file left behind (host only, no model, no GPU).
#ifdef _WIN32
#include <process.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

#include "core/spec/mtp_scorer.h"
#include "testing/test_guard.h"
#include "testing/test_support.h"

using namespace tona::backend;

namespace {

constexpr int D = 16, RANK = 16;
constexpr size_t VOCAB = 300, ROW = 24;

MtpScorer make_fake() {
    MtpScorer s;
    s.rank = RANK;
    s.basis_t.resize((size_t)RANK * D), s.scale.resize(VOCAB), s.rows.resize(VOCAB * RANK);
    for (size_t i = 0; i < s.basis_t.size(); i++) s.basis_t[i] = (float)i * 0.5f;
    for (size_t i = 0; i < VOCAB; i++) s.scale[i] = 1.0f + (float)i;
    for (size_t i = 0; i < s.rows.size(); i++) s.rows[i] = (int8_t)(i % 100);
    return s;
}

uint64_t fingerprint_of(const std::vector<uint8_t>& head, uint32_t type = 7) {
    return head_fingerprint(type, head.size(), VOCAB,
                            [&](size_t row, uint8_t* dst, size_t n) { std::copy_n(&head[row * ROW], n, dst); });
}

void test_fingerprint() {
    std::vector<uint8_t> head(VOCAB * ROW);
    for (size_t i = 0; i < head.size(); i++) head[i] = (uint8_t)(i * 31 + 7);
    const uint64_t fp = fingerprint_of(head);
    EXPECT(fp == fingerprint_of(head));
    EXPECT(fp != fingerprint_of(head, 8));  // type
    for (size_t row : {size_t{0}, size_t{64}, size_t{128}, VOCAB - 1}) {
        std::vector<uint8_t> other = head;
        other[row * ROW + 3] ^= 1;
        EXPECT(fp != fingerprint_of(other));  // a sampled row
    }
    EXPECT(fp !=
           head_fingerprint(7, head.size() + ROW, VOCAB, [&](size_t, uint8_t* d, size_t n) { std::fill_n(d, n, 0); }));
}

// Files of another head, rank or vocabulary are not read
void test_mismatch(const std::string& path, const MtpScorer& s, uint64_t fp) {
    const MtpScorer ok = read_mtp_scorer(path, RANK, D, VOCAB, fp);
    EXPECT(ok.rank == RANK && ok.rows == s.rows && ok.scale == s.scale && ok.basis_t == s.basis_t);
    EXPECT(read_mtp_scorer(path, RANK, D, VOCAB, fp + 1).rank == 0);             // another head
    EXPECT(read_mtp_scorer(path, RANK, D, VOCAB, fp ^ (1ULL << 40)).rank == 0);  // high half of the fingerprint
    EXPECT(read_mtp_scorer(path, 32, D, VOCAB, fp).rank == 0);                   // another rank
    EXPECT(read_mtp_scorer(path, RANK, D, VOCAB + 1, fp).rank == 0);             // another vocabulary
}

// Truncated, too long, and the magic of format version 1
void test_damaged(const std::string& path, const MtpScorer& s, uint64_t fp) {
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
    EXPECT(read_mtp_scorer(path, RANK, D, VOCAB, fp).rank == 0);
    EXPECT(write_mtp_scorer(path, s, D, VOCAB, fp));
    std::ofstream(path, std::ios::binary | std::ios::app).put('x');
    EXPECT(read_mtp_scorer(path, RANK, D, VOCAB, fp).rank == 0);
    EXPECT(write_mtp_scorer(path, s, D, VOCAB, fp));
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    const uint32_t old_magic = 0x31435354;
    f.write(reinterpret_cast<const char*>(&old_magic), 4);
    f.close();
    EXPECT(read_mtp_scorer(path, RANK, D, VOCAB, fp).rank == 0);
}

void test_file(const std::filesystem::path& dir) {
    const std::string path = (dir / "scorer").string();
    const MtpScorer s = make_fake();
    const uint64_t fp = 0x1122334455667788ULL;
    EXPECT(write_mtp_scorer(path, s, D, VOCAB, fp));
    EXPECT(!std::filesystem::exists(path + ".tmp"));
    test_mismatch(path, s, fp);
    EXPECT(read_mtp_scorer((dir / "missing").string(), RANK, D, VOCAB, fp).rank == 0);
    test_damaged(path, s, fp);
    // not writable: false, nothing left behind
    EXPECT(!write_mtp_scorer((dir / "no" / "such" / "scorer").string(), s, D, VOCAB, fp));
    EXPECT(!std::filesystem::exists(dir / "no"));
}

void test_symlink_permissions_and_concurrency(const std::filesystem::path& dir) {
    const MtpScorer s = make_fake();
    const uint64_t fp = 0xaabbccddeeff0011ULL;
    const std::filesystem::path target_dir = dir / "sec";
    std::filesystem::create_directories(target_dir);
    const std::filesystem::path victim = target_dir / "victim.txt";
    {
        std::ofstream vf(victim, std::ios::binary);
        vf << "untouched-victim-data";
    }
    const std::string scorer_path = (target_dir / "scorer.bin").string();
    const std::filesystem::path legacy_tmp = scorer_path + ".tmp";
#ifndef _WIN32
    std::error_code ec;
    std::filesystem::create_symlink(victim, legacy_tmp, ec);
    EXPECT(!ec);
#endif
    EXPECT(write_mtp_scorer(scorer_path, s, D, VOCAB, fp));
    // Victim file is untouched and the pre-existing .tmp symlink was neither followed nor removed.
    {
        std::ifstream vf(victim, std::ios::binary);
        std::string content;
        vf >> content;
        EXPECT(content == "untouched-victim-data");
    }
#ifndef _WIN32
    EXPECT(std::filesystem::is_symlink(legacy_tmp));
    struct stat st{};
    EXPECT(::stat(scorer_path.c_str(), &st) == 0);
    EXPECT((st.st_mode & 0777) == 0600);
#endif
    const MtpScorer reloaded = read_mtp_scorer(scorer_path, RANK, D, VOCAB, fp);
    EXPECT(reloaded.rank == RANK && reloaded.rows == s.rows && reloaded.scale == s.scale);

    // Concurrent writes to the same destination never corrupt the cache or leak temp files.
    const std::string race_path = (target_dir / "race.bin").string();
    auto writer = [&] {
        for (int i = 0; i < 8; ++i) EXPECT(write_mtp_scorer(race_path, s, D, VOCAB, fp));
    };
    std::thread t1(writer), t2(writer);
    t1.join();
    t2.join();
    const MtpScorer raced = read_mtp_scorer(race_path, RANK, D, VOCAB, fp);
    EXPECT(raced.rank == RANK && raced.rows == s.rows);
    for (const auto& entry : std::filesystem::directory_iterator(target_dir))
        EXPECT(!entry.path().filename().string().starts_with("race.bin.tmp"));

    // Rename failure (destination is an existing directory) removes the temp file cleanly.
    const std::filesystem::path dir_target = target_dir / "occupied_dir";
    std::filesystem::create_directories(dir_target);
    EXPECT(!write_mtp_scorer(dir_target.string(), s, D, VOCAB, fp));
    for (const auto& entry : std::filesystem::directory_iterator(target_dir))
        EXPECT(!entry.path().filename().string().starts_with("occupied_dir.tmp"));
}

// Minimal valid GGUF v3 file with a single F32 2D tensor [d, vocab] for testing make_mtp_scorer / load_or_make.
void write_f32_head_gguf(const std::filesystem::path& path, const std::vector<float>& w, int d, size_t vocab) {
    std::ofstream f(path, std::ios::binary);
    auto u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
    f.write("GGUF", 4);
    u32(3);  // version
    u64(1);  // n_tensors
    u64(0);  // n_kv
    const std::string name = "output.weight";
    u64(name.size());
    f.write(name.data(), (std::streamsize)name.size());
    u32(2);  // n_dims
    u64((uint64_t)d);
    u64((uint64_t)vocab);
    u32(0);  // GGML_TYPE_F32
    u64(0);  // offset
    const size_t pos = (size_t)f.tellp();
    const size_t pad = (32 - (pos % 32)) % 32;
    for (size_t i = 0; i < pad; i++) f.put('\0');
    f.write(reinterpret_cast<const char*>(w.data()), (std::streamsize)(w.size() * sizeof(float)));
}

std::vector<float> make_rank_matrix(int d, size_t vocab, int rank) {
    // Rank-r matrix plus a zero row (row 0) so both subspace recovery and zero-row scaling are tested
    std::vector<float> w(vocab * (size_t)d, 0.0f);
    for (size_t r = 1; r < vocab; r++)
        for (int c = 0; c < d; c++)
            for (int k = 0; k < rank; k++)
                w[r * (size_t)d + (size_t)c] +=
                    std::sin((float)(r * (size_t)(k + 1)) * 0.37f) * std::cos((float)((c + 1) * (k + 2)) * 0.51f);
    return w;
}

void check_scorer_math(const MtpScorer& s, const std::vector<float>& w, int d, size_t vocab, int rank) {
    EXPECT(s.rank == rank && s.basis_t.size() == (size_t)rank * d);
    EXPECT(s.scale.size() == vocab && s.rows.size() == vocab * (size_t)rank);
    EXPECT(std::fabs(s.scale[0] - 1.0f) < 1e-6f);
    for (int k = 0; k < rank; k++) EXPECT(s.rows[(size_t)k] == 0);
    for (int a = 0; a < rank; a++) {
        for (int b = 0; b < rank; b++) {
            double dot = 0.0;
            for (int j = 0; j < d; j++) dot += (double)s.basis_t[(size_t)a * d + j] * s.basis_t[(size_t)b * d + j];
            EXPECT(std::fabs(dot - (a == b ? 1.0 : 0.0)) < 1e-4);
        }
    }
    for (size_t r = 1; r < vocab; r += 7) {
        for (int k = 0; k < rank; k++) {
            double exact = 0.0;
            for (int j = 0; j < d; j++) exact += (double)w[r * d + j] * s.basis_t[(size_t)k * d + j];
            const double approx = (double)s.rows[r * rank + (size_t)k] * s.scale[r];
            EXPECT(std::fabs(exact - approx) <= (double)s.scale[r] + 1e-4);
        }
    }
}

void test_make_and_load_scorer(const std::filesystem::path& dir) {
    constexpr int d = 16, rank = 4;
    constexpr size_t vocab = 64;
    const std::vector<float> w = make_rank_matrix(d, vocab, rank);
    const std::filesystem::path gp = dir / "head.gguf";
    write_f32_head_gguf(gp, w, d, vocab);
    const tona::Gguf g(gp.string());
    const tona::TensorInfo* head = g.find("output.weight");
    EXPECT(head != nullptr);
    if (!head) return;

    const MtpScorer s = make_mtp_scorer(g, *head, d, vocab, rank);
    check_scorer_math(s, w, d, vocab, rank);

    // load_or_make_mtp_scorer: cold build -> warm cache hit -> stale cache rebuild -> XDG_CACHE_HOME fallback
    const std::string cache_file = (dir / "sub" / "custom.scorer").string();
    const MtpScorer built = load_or_make_mtp_scorer(g, *head, rank, gp.string(), cache_file.c_str());
    EXPECT(built.rank == rank && built.rows == s.rows && built.scale == s.scale);
    EXPECT(std::filesystem::exists(cache_file));
    const MtpScorer loaded = load_or_make_mtp_scorer(g, *head, rank, gp.string(), cache_file.c_str());
    EXPECT(loaded.rank == rank && loaded.rows == s.rows && loaded.basis_t == s.basis_t);
    {
        std::ofstream bad(cache_file, std::ios::binary | std::ios::trunc);
        bad << "corrupt";
    }
    const MtpScorer rebuilt = load_or_make_mtp_scorer(g, *head, rank, gp.string(), cache_file.c_str());
    EXPECT(rebuilt.rank == rank && rebuilt.rows == s.rows);

    const std::string xdg = (dir / "xdg_cache").string();
    tona::test::set_env("XDG_CACHE_HOME", xdg.c_str());
    const MtpScorer via_default = load_or_make_mtp_scorer(g, *head, rank, gp.string(), nullptr);
    EXPECT(via_default.rank == rank && via_default.rows == s.rows);
    EXPECT(std::filesystem::exists(gp.string() + ".mtp-scorer-r4"));
    const MtpScorer via_xdg = load_or_make_mtp_scorer(g, *head, rank, "/nonexistent_dir_tona/m.gguf", nullptr);
    EXPECT(via_xdg.rank == rank && via_xdg.rows == s.rows);
#ifndef _WIN32
    const std::filesystem::path xdg_tona = dir / "xdg_cache" / "tona";
    struct stat xdg_st{};
    EXPECT(::stat(xdg_tona.c_str(), &xdg_st) == 0 && (xdg_st.st_mode & 0777) == 0700);

    // World-writable model directory: never write sidecar next to the model; fall back to private cache_dir().
    const std::filesystem::path shared_dir = dir / "world_writable";
    std::filesystem::create_directories(shared_dir);
    const std::filesystem::path shared_gp = shared_dir / "head.gguf";
    write_f32_head_gguf(shared_gp, w, d, vocab);
    EXPECT(::chmod(shared_dir.c_str(), 0777) == 0);
    const std::string xdg2 = (dir / "xdg_private").string();
    tona::test::set_env("XDG_CACHE_HOME", xdg2.c_str());
    const MtpScorer via_private = load_or_make_mtp_scorer(g, *head, rank, shared_gp.string(), nullptr);
    EXPECT(via_private.rank == rank && via_private.rows == s.rows);
    EXPECT(!std::filesystem::exists(shared_gp.string() + ".mtp-scorer-r4"));
    const std::filesystem::path priv_dir = dir / "xdg_private" / "tona";
    struct stat priv_st{};
    EXPECT(::stat(priv_dir.c_str(), &priv_st) == 0 && (priv_st.st_mode & 0777) == 0700);
    bool found_private_file = false;
    for (const auto& entry : std::filesystem::directory_iterator(priv_dir)) {
        struct stat fst{};
        EXPECT(::stat(entry.path().c_str(), &fst) == 0 && (fst.st_mode & 0777) == 0600);
        found_private_file = true;
    }
    EXPECT(found_private_file);
    EXPECT(::chmod(shared_dir.c_str(), 0700) == 0);

    // Unwritable fallback cache dir (regular file at XDG_CACHE_HOME): still computes and returns scorer cleanly.
    const std::filesystem::path xdg_file = dir / "xdg_not_a_dir";
    {
        std::ofstream f(xdg_file);
        f << "block";
    }
    tona::test::set_env("XDG_CACHE_HOME", xdg_file.string().c_str());
    const MtpScorer unkept = load_or_make_mtp_scorer(g, *head, rank, "/nonexistent_dir_tona/m.gguf", nullptr);
    EXPECT(unkept.rank == rank && unkept.rows == s.rows);
#endif
    tona::test::unset_env("XDG_CACHE_HOME");
}

void test_win_replace_retry() {
    EXPECT(detail::should_retry_win_replace(detail::kWinErrorSharingViolation, false));
    EXPECT(detail::should_retry_win_replace(detail::kWinErrorAccessDenied, false));
    EXPECT(!detail::should_retry_win_replace(detail::kWinErrorSharingViolation, true));
    EXPECT(!detail::should_retry_win_replace(detail::kWinErrorAccessDenied, true));
    EXPECT(!detail::should_retry_win_replace(2, false));  // ERROR_FILE_NOT_FOUND

    // Transient sharing and access-denied errors succeed after bounded retries with linear backoff.
    int attempts = 0;
    std::vector<int> waits;
    const auto record_wait = [&](int ms) { waits.push_back(ms); };
    EXPECT(detail::retry_win_replace(
        detail::kWinReplaceMaxAttempts,
        [&](uint32_t& err, bool& dst_is_dir) {
            ++attempts;
            dst_is_dir = false;
            if (attempts == 1) {
                err = detail::kWinErrorSharingViolation;
                return false;
            }
            if (attempts == 2) {
                err = detail::kWinErrorAccessDenied;
                return false;
            }
            return true;
        },
        record_wait));
    EXPECT(attempts == 3 && waits == std::vector<int>({1, 2}));

    // Occupied destination directory fails immediately without sleeping.
    attempts = 0;
    waits.clear();
    EXPECT(!detail::retry_win_replace(
        detail::kWinReplaceMaxAttempts,
        [&](uint32_t& err, bool& dst_is_dir) {
            ++attempts;
            err = detail::kWinErrorAccessDenied;
            dst_is_dir = true;
            return false;
        },
        record_wait));
    EXPECT(attempts == 1 && waits.empty());

    // Non-retryable error fails immediately without sleeping.
    attempts = 0;
    waits.clear();
    EXPECT(!detail::retry_win_replace(
        detail::kWinReplaceMaxAttempts,
        [&](uint32_t& err, bool& dst_is_dir) {
            ++attempts;
            err = 3;  // ERROR_PATH_NOT_FOUND
            dst_is_dir = false;
            return false;
        },
        record_wait));
    EXPECT(attempts == 1 && waits.empty());

    // Exhausted attempts fail cleanly without sleeping after the final attempt.
    attempts = 0;
    waits.clear();
    EXPECT(!detail::retry_win_replace(
        4,
        [&](uint32_t& err, bool& dst_is_dir) {
            ++attempts;
            err = detail::kWinErrorSharingViolation;
            dst_is_dir = false;
            return false;
        },
        record_wait));
    EXPECT(attempts == 4 && waits == std::vector<int>({1, 2, 3}));
}

}  // namespace

int main() {
    return tona::test::run("mtp_scorer", [] {
        const tona::test::TempDir dir("mtp-scorer");
        test_fingerprint();
        test_file(dir.path());
        test_symlink_permissions_and_concurrency(dir.path());
        test_make_and_load_scorer(dir.path());
        test_win_replace_retry();
    });
}
