// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The scorer cache of the dynamic MTP rows: fingerprint of the head, rejection of a file of another head, of another
// rank and of a truncated one, no temporary file left behind (host only, no model, no GPU).
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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
    tona::test::unset_env("XDG_CACHE_HOME");
}

}  // namespace

int main() {
    return tona::test::run("mtp_scorer", [] {
        const tona::test::TempDir dir("mtp-scorer");
        test_fingerprint();
        test_file(dir.path());
        test_make_and_load_scorer(dir.path());
    });
}
