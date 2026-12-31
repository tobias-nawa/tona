// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Fixtures of the tests of checkpoints written in pieces (#1644): a snapshot with two KV planes, the generator
// environment, and the check that a file equals the whole-snapshot file of its prompt.
#pragma once

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_base.h"
#include "server/cache/checkpoint_put.h"
#include "server/checkpoint_file.h"
#include "server/engine.h"
#include "testing/lilicorr_fixture.h"
#include "testing/recovery_backend.h"
#include "testing/test_support.h"

namespace pieces_fixture {

using namespace tona::server;
using tona::test::RecoveryBackend;
namespace fs = std::filesystem;

constexpr size_t kPos = 1000, kPlaneRow = 128;

inline std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

inline size_t count_ext(const fs::path& dir, const char* ext) {
    size_t n = 0;
    for (const auto& f : fs::directory_iterator(dir))
        if (f.path().extension() == ext) ++n;
    return n;
}

inline tona::backend::HostSnap make_snap() {
    tona::backend::HostSnap h;
    for (size_t i = 0; i < kPos; ++i) h.tokens.push_back(static_cast<int32_t>(10 + (i * 5) % 4));
    h.pos = kPos, h.commit = 2, h.parity = 1, h.rope_delta = -3;
    h.state.assign(64, 1), h.dring.assign(16, 5);
    h.kv.resize(2 * kPos * kPlaneRow);
    for (size_t i = 0; i < h.kv.size(); ++i) h.kv[i] = static_cast<uint8_t>(i * 13 + i / 251);
    h.image_tags = {{3, 4, 5, 6, {}}};
    return h;
}

// The rows of the snapshot's own KV, copied into scratch like a backend with device memory does
inline KvPieces pieces_of(const tona::backend::HostSnap& h, size_t piece_bytes, int* reads) {
    KvPieces kv;
    kv.piece_bytes = piece_bytes;
    kv.planes = {{kPlaneRow, kPos}, {kPlaneRow, kPos}};
    kv.rows = [&h, reads](size_t plane, size_t row0, size_t rows, uint8_t* scratch) {
        ++*reads;
        std::memcpy(scratch, h.kv.data() + (plane * kPos + row0) * kPlaneRow, rows * kPlaneRow);
        return scratch;
    };
    return kv;
}

struct Env {
    const tona::ModelBase& model;
    const tona::Tokenizer& tok;
    const tona::server::ChatFormat& chat;
};

// Sets a variable for its lifetime and puts the old value back (a case may override a value set for the whole test)
struct EnvVar {
    std::string key, old_val;
    bool had = false;
    EnvVar(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) had = true, old_val = cur;
        tona::test::set_env(k, v);
    }
    ~EnvVar() {
        if (had)
            tona::test::set_env(key.c_str(), old_val.c_str());
        else
            tona::test::unset_env(key.c_str());
    }
    EnvVar(const EnvVar&) = delete;
    EnvVar& operator=(const EnvVar&) = delete;
};

// The free RAM the engine sees in a test, fixed so that a busy machine cannot change which cases write a file: a case
// that tests a low value sets its own
inline constexpr const char* kPlentyOfRamGb = "1000";

inline std::vector<int32_t> prompt_of(size_t n) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = 10 + static_cast<int32_t>((i * 5) % 4);
    return out;
}

// The only .bin of `dir` has the bytes of the whole-snapshot file of `prompt` after its head and logits (the file has
// them, the reference none)
inline bool file_equals_whole(const fs::path& dir, const fs::path& want, const std::vector<int32_t>& prompt) {
    tona::backend::HostSnap h;
    RecoveryBackend ref(tona::test::lc::VOCAB, 4096);
    ref.enable_pieces();
    ref.prefill(prompt.data(), static_cast<int>(prompt.size()), nullptr);
    ref.save_state();
    ref.stash(h);
    if (!write_checkpoint(want.string(), 0, {}, h)) return false;
    std::string got;
    for (const auto& f : fs::directory_iterator(dir))
        if (f.path().extension() == ".bin") got = slurp(f.path());
    DiskHead hd{};
    if (got.size() < sizeof hd) return false;
    std::memcpy(&hd, got.data(), sizeof hd);
    const size_t tokens_end = sizeof hd + hd.ntok * sizeof(int32_t);
    const std::string ref_bytes = slurp(want);
    return hd.n_logits > 0 && got.size() == ref_bytes.size() + hd.n_logits * sizeof(float) &&
           got.substr(tokens_end + hd.n_logits * sizeof(float)) == ref_bytes.substr(tokens_end);
}

// A clock that moves by 0.1 microsecond per reading: no prefill slice is long enough to be measured, so the budget of a
// file (the time to compute its tokens again) has no limit and a slow machine (a sanitizer) cannot end a write by it
inline std::function<double()> unmeasured_clock() {
    auto t = std::make_shared<double>(0.0);
    return [t] { return *t += 1e-4; };
}

// Passes like a stream's decode between two pieces: the job goes on one piece per pump
inline void decode_pass(RecoveryBackend& be) {
    const int32_t tok = 11;
    be.forward(&tok, 1);
    be.commit(1);
}

struct JobEnv {
    fs::path dir;
    std::unique_ptr<EnvVar> prompt_cache, free_ram;
    JobEnv(const fs::path& base, const char* name) : dir(base / name) {
        fs::create_directories(dir);
        prompt_cache = std::make_unique<EnvVar>("TONA_PROMPT_CACHE", dir.string().c_str());
        free_ram = std::make_unique<EnvVar>("TONA_TEST_FREE_RAM_GB",
                                            std::to_string(tona::backend::transient_floor_gb() + 0.5).c_str());
    }
};

}  // namespace pieces_fixture
