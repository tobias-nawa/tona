// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/spec/mtp_scorer.h"

#ifdef _WIN32
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>

#include "cpu/team_pool.h"
#include "gguf/quant.h"

namespace tona::backend {

namespace {

constexpr uint32_t kMagic = 0x32435354;  // 'TSC2': format version 2 of the scorer cache (1 had no fingerprint)
constexpr size_t kHeaderWords = 8;       // magic, rank, d, vocab, fingerprint (lo, hi), reserved x 2
constexpr size_t kChunk = 2048;          // head rows per step
// Every 2nd row for W^T W: the top subspace is the same (recall of the draft rows 99.27 % against 99.20 % with all
// rows on real head inputs, research/measurements/2026-11-12-mtp-dynamic-head.md), at half the time
constexpr size_t kGramStride = 2;
constexpr int kIterations = 12;  // as llama.cpp 30380; 12 and 40 gave the same recall

// Rows [r0, r0 + n) of the head as float [n][d]
void head_chunk(const Gguf& g, const TensorInfo& head, size_t r0, size_t n, int d, std::vector<float>& out) {
    const size_t rb = head.bytes / head.dims[1];
    out.resize(n * (size_t)d);
    if (n == 0) return;
    const int nt = static_cast<int>(std::min<int64_t>(cpu::default_threads(), static_cast<int64_t>(n)));
    cpu::TeamPool::instance().run(nt, [&](cpu::Team& team) {
        std::vector<uint8_t> src(rb);
        team.blocks(static_cast<int64_t>(n), [&](int64_t i) {
            g.read(head, (uint64_t)(r0 + (size_t)i) * rb, src.data(), rb);
            dequantize_row(head.type, src.data(), &out[(size_t)i * d], d);
        });
    });
}

// G += C^T C over every kGramStride-th row of the chunk C [n][d], lower triangle (G is [d][d], double)
void add_gram(const std::vector<float>& c, size_t n, int d, std::vector<double>& gram) {
    const size_t m = (n + kGramStride - 1) / kGramStride;
    std::vector<float> ct((size_t)d * m);
    for (size_t i = 0; i < m; i++)
        for (int k = 0; k < d; k++) ct[(size_t)k * m + i] = c[i * kGramStride * (size_t)d + k];
    cpu::parallel_for_dynamic(d, 8, [&](int64_t ii) {
        const int i = static_cast<int>(ii);
        const float* a = &ct[(size_t)i * m];
        for (int j = 0; j <= i; j++) {
            const float* b = &ct[(size_t)j * m];
            float s = 0;
            for (size_t k = 0; k < m; k++) s += a[k] * b[k];
            gram[(size_t)i * d + j] += s;
        }
    });
}

// Orthonormal columns (modified Gram-Schmidt) of q [d][r], column-major in qt [r][d]
void orthonormalize(std::vector<double>& qt, int r, int d) {
    for (int c = 0; c < r; c++) {
        double* v = &qt[(size_t)c * d];
        for (int p = 0; p < c; p++) {
            const double* u = &qt[(size_t)p * d];
            double dot = 0;
            for (int k = 0; k < d; k++) dot += u[k] * v[k];
            for (int k = 0; k < d; k++) v[k] -= dot * u[k];
        }
        double nn = 0;
        for (int k = 0; k < d; k++) nn += v[k] * v[k];
        nn = std::sqrt(nn);
        for (int k = 0; k < d; k++) v[k] = nn > 0 ? v[k] / nn : 0;
    }
}

// Top-r subspace of the symmetric matrix G (lower triangle filled) by subspace iteration from a fixed random start
std::vector<double> top_subspace(std::vector<double>& gram, int d, int r) {
    for (int i = 0; i < d; i++)
        for (int j = i + 1; j < d; j++) gram[(size_t)i * d + j] = gram[(size_t)j * d + i];
    std::vector<double> q((size_t)r * d), z((size_t)r * d);
    uint64_t state = 0x853c49e6748fea9bULL;  // splitmix64
    for (double& v : q) {
        uint64_t x = (state += 0x9e3779b97f4a7c15ULL);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        v = (double)((x ^ (x >> 31)) >> 11) / 9007199254740992.0 - 0.5;
    }
    orthonormalize(q, r, d);
    for (int it = 0; it < kIterations; it++) {
        cpu::parallel_for(r, [&](int64_t cc) {
            const int c = static_cast<int>(cc);
            for (int i = 0; i < d; i++) {
                const double* gi = &gram[(size_t)i * d];
                const double* qc = &q[(size_t)c * d];
                double s = 0;
                for (int k = 0; k < d; k++) s += gi[k] * qc[k];
                z[(size_t)c * d + i] = s;
            }
        });
        q = z;
        orthonormalize(q, r, d);
    }
    return q;
}

// Scorer rows of the chunk: p = C B, int8 with a scale per row
void score_chunk(const std::vector<float>& c, size_t n, int d, const std::vector<float>& bt, MtpScorer& s, size_t r0) {
    const int r = s.rank;
    if (n == 0) return;
    const int nt = static_cast<int>(std::min<int64_t>(cpu::default_threads(), static_cast<int64_t>(n)));
    cpu::TeamPool::instance().run(nt, [&](cpu::Team& team) {
        std::vector<float> p((size_t)r);
        team.blocks(static_cast<int64_t>(n), [&](int64_t i) {
            float amax = 0;
            for (int k = 0; k < r; k++) {
                float acc = 0;
                const float* w = &c[(size_t)i * d];
                const float* b = &bt[(size_t)k * d];
                for (int j = 0; j < d; j++) acc += w[j] * b[j];
                p[(size_t)k] = acc, amax = std::max(amax, std::fabs(acc));
            }
            const float sc = amax > 0 ? amax / 127.0f : 1.0f;
            s.scale[r0 + (size_t)i] = sc;
            for (int k = 0; k < r; k++)
                s.rows[(r0 + (size_t)i) * r + (size_t)k] = (int8_t)std::lrintf(p[(size_t)k] / sc);
        });
    });
}

}  // namespace

MtpScorer make_mtp_scorer(const Gguf& g, const TensorInfo& head, int d, size_t vocab, int rank) {
    std::vector<double> gram((size_t)d * d, 0.0);
    std::vector<float> c;
    for (size_t r0 = 0; r0 < vocab; r0 += kChunk) {
        const size_t n = std::min(kChunk, vocab - r0);
        head_chunk(g, head, r0, n, d, c);
        add_gram(c, n, d, gram);
    }
    const std::vector<double> q = top_subspace(gram, d, rank);
    MtpScorer s;
    s.rank = rank;
    s.basis_t.assign(q.begin(), q.end());
    s.scale.resize(vocab), s.rows.resize(vocab * (size_t)rank);
    for (size_t r0 = 0; r0 < vocab; r0 += kChunk) {
        const size_t n = std::min(kChunk, vocab - r0);
        head_chunk(g, head, r0, n, d, c);
        score_chunk(c, n, d, s.basis_t, s, r0);
    }
    return s;
}

uint64_t head_fingerprint(uint32_t type, uint64_t bytes, size_t rows, const RowReader& read_row) {
    uint64_t h = 0xcbf29ce484222325ULL;
    auto mix = [&h](const uint8_t* p, size_t n) {
        for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ULL;
    };
    mix(reinterpret_cast<const uint8_t*>(&type), sizeof type);
    mix(reinterpret_cast<const uint8_t*>(&bytes), sizeof bytes);
    if (rows == 0) return h;
    const size_t rb = (size_t)(bytes / rows);
    std::vector<uint8_t> row(rb);
    const auto one = [&](size_t r) { read_row(r, row.data(), rb), mix(row.data(), rb); };
    one(0);
    for (size_t r = 64; r < rows - 1; r += 64) one(r);
    one(rows - 1);
    return h;
}

MtpScorer read_mtp_scorer(const std::string& path, int rank, int d, size_t vocab, uint64_t fingerprint) {
    MtpScorer s;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return s;
    const size_t want = kHeaderWords * 4 + ((size_t)rank * d + vocab) * 4 + vocab * (size_t)rank;
    if ((size_t)in.tellg() != want) return s;
    in.seekg(0);
    uint32_t h[kHeaderWords] = {};
    if (!in.read(reinterpret_cast<char*>(h), sizeof h)) return s;
    if (h[0] != kMagic || (int)h[1] != rank || (int)h[2] != d || h[3] != vocab) return s;
    if (h[4] != (uint32_t)fingerprint || h[5] != (uint32_t)(fingerprint >> 32)) return s;
    s.basis_t.resize((size_t)rank * d), s.scale.resize(vocab), s.rows.resize(vocab * (size_t)rank);
    in.read(reinterpret_cast<char*>(s.basis_t.data()), (std::streamsize)(s.basis_t.size() * 4));
    in.read(reinterpret_cast<char*>(s.scale.data()), (std::streamsize)(s.scale.size() * 4));
    in.read(reinterpret_cast<char*>(s.rows.data()), (std::streamsize)s.rows.size());
    if (in) s.rank = rank;
    return s;
}

namespace detail {

bool should_retry_win_replace(uint32_t err, bool dst_is_dir) {
    if (dst_is_dir) return false;
    return err == kWinErrorSharingViolation || err == kWinErrorAccessDenied;
}

bool retry_win_replace(int max_attempts, const std::function<bool(uint32_t&, bool&)>& try_move,
                       const std::function<void(int)>& wait_ms) {
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        uint32_t err = 0;
        bool dst_is_dir = false;
        if (try_move(err, dst_is_dir)) return true;
        if (!should_retry_win_replace(err, dst_is_dir)) return false;
        if (attempt + 1 < max_attempts) wait_ms(attempt + 1);
    }
    return false;
}

}  // namespace detail

namespace {

struct ByteChunk {
    const void* data;
    size_t size;
};

constexpr int kTmpCreateAttempts = 8;

uint64_t current_pid() {
#ifdef _WIN32
    return static_cast<uint64_t>(_getpid());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

std::string unique_tmp_path(const std::string& path) {
    static std::atomic<uint64_t> counter{0};
    const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
    return path + ".tmp." + std::to_string(current_pid()) + "." + std::to_string(seq);
}

#ifdef _WIN32
bool write_handle_all(HANDLE h, const void* data, size_t size) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    while (off < size) {
        const size_t step = std::min<size_t>(size - off, 0x40000000u);
        DWORD written = 0;
        if (!WriteFile(h, p + off, static_cast<DWORD>(step), &written, nullptr) || written == 0) return false;
        off += static_cast<size_t>(written);
    }
    return true;
}

bool write_private_chunks(const std::string& path, const std::array<ByteChunk, 4>& chunks, std::string& out_tmp) {
    HANDLE h = INVALID_HANDLE_VALUE;
    for (int attempt = 0; attempt < kTmpCreateAttempts; ++attempt) {
        out_tmp = unique_tmp_path(path);
        const std::wstring wtmp = std::filesystem::path(out_tmp).wstring();
        h = CreateFileW(wtmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (h != INVALID_HANDLE_VALUE) break;
        if (GetLastError() != ERROR_FILE_EXISTS) {
            out_tmp.clear();
            return false;
        }
    }
    if (h == INVALID_HANDLE_VALUE) {
        out_tmp.clear();
        return false;
    }
    bool ok = true;
    for (const ByteChunk& c : chunks) {
        if (c.size > 0 && !write_handle_all(h, c.data, c.size)) {
            ok = false;
            break;
        }
    }
    if (ok && !FlushFileBuffers(h)) ok = false;
    if (!CloseHandle(h)) ok = false;
    return ok;
}

bool atomic_replace(const std::string& tmp, const std::string& dst) {
    static_assert(detail::kWinErrorAccessDenied == static_cast<uint32_t>(ERROR_ACCESS_DENIED));
    static_assert(detail::kWinErrorSharingViolation == static_cast<uint32_t>(ERROR_SHARING_VIOLATION));
    const std::wstring wtmp = std::filesystem::path(tmp).wstring();
    const std::wstring wdst = std::filesystem::path(dst).wstring();
    return detail::retry_win_replace(
        detail::kWinReplaceMaxAttempts,
        [&](uint32_t& err, bool& dst_is_dir) {
            if (MoveFileExW(wtmp.c_str(), wdst.c_str(), MOVEFILE_REPLACE_EXISTING) != 0) return true;
            err = static_cast<uint32_t>(GetLastError());
            const DWORD attr = GetFileAttributesW(wdst.c_str());
            dst_is_dir = (attr != INVALID_FILE_ATTRIBUTES) && ((attr & FILE_ATTRIBUTE_DIRECTORY) != 0);
            return false;
        },
        [](int ms) { Sleep(static_cast<DWORD>(ms)); });
}
#else
bool write_fd_all(int fd, const void* data, size_t size) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    while (off < size) {
        const ssize_t n = ::write(fd, p + off, size - off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

bool sync_fd(int fd) {
    while (::fsync(fd) != 0) {
        if (errno == EINTR) continue;
        return errno == EINVAL;
    }
    return true;
}

bool write_private_chunks(const std::string& path, const std::array<ByteChunk, 4>& chunks, std::string& out_tmp) {
    int fd = -1;
    for (int attempt = 0; attempt < kTmpCreateAttempts; ++attempt) {
        out_tmp = unique_tmp_path(path);
        fd = ::open(out_tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd >= 0) break;
        if (errno != EEXIST) {
            out_tmp.clear();
            return false;
        }
    }
    if (fd < 0) {
        out_tmp.clear();
        return false;
    }
    bool ok = true;
    for (const ByteChunk& c : chunks) {
        if (c.size > 0 && !write_fd_all(fd, c.data, c.size)) {
            ok = false;
            break;
        }
    }
    if (ok && !sync_fd(fd)) ok = false;
    if (::close(fd) != 0) ok = false;
    return ok;
}

bool atomic_replace(const std::string& tmp, const std::string& dst) {
    return std::rename(tmp.c_str(), dst.c_str()) == 0;
}
#endif

// $XDG_CACHE_HOME/tona, else ~/.cache/tona (or %LOCALAPPDATA%/tona on Windows); empty if none is known
std::string cache_dir() {
    const char* x = std::getenv("XDG_CACHE_HOME");
    if (x && *x) return std::string(x) + "/tona";
#ifdef _WIN32
    const char* local = std::getenv("LOCALAPPDATA");
    if (local && *local) return std::string(local) + "/tona";
    const char* prof = std::getenv("USERPROFILE");
    return prof && *prof ? std::string(prof) + "/.cache/tona" : std::string();
#else
    const char* home = std::getenv("HOME");
    return home && *home ? std::string(home) + "/.cache/tona" : std::string();
#endif
}

bool ensure_private_dir(const std::filesystem::path& dir) {
    if (dir.empty()) return false;
    std::error_code ec;
    if (const auto parent = dir.parent_path(); !parent.empty()) std::filesystem::create_directories(parent, ec);
    if (ec) return false;
#ifdef _WIN32
    std::filesystem::create_directories(dir, ec);
    return !ec;
#else
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) return false;
    struct stat st{};
    if (::lstat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != ::geteuid()) return false;
    return ::chmod(dir.c_str(), 0700) == 0;
#endif
}

bool is_safe_sidecar_dir(const std::filesystem::path& dir) {
    const std::filesystem::path check = dir.empty() ? std::filesystem::path(".") : dir;
#ifdef _WIN32
    std::error_code ec;
    return std::filesystem::is_directory(check, ec);
#else
    struct stat st{};
    if (::stat(check.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
    return st.st_uid == ::geteuid() && (st.st_mode & S_IWOTH) == 0;
#endif
}

bool is_world_writable_dir(const std::filesystem::path& dir) {
#ifdef _WIN32
    (void)dir;
    return false;
#else
    const std::filesystem::path check = dir.empty() ? std::filesystem::path(".") : dir;
    struct stat st{};
    if (::stat(check.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
    return (st.st_mode & S_IWOTH) != 0;
#endif
}

struct CacheCandidate {
    std::string path;
    bool is_private_cache;
    bool is_sidecar;
};

std::string persist_mtp_scorer(const std::vector<CacheCandidate>& candidates, const MtpScorer& s, int d, size_t vocab,
                               uint64_t fp) {
    for (const CacheCandidate& c : candidates) {
        const std::filesystem::path parent = std::filesystem::path(c.path).parent_path();
        if (c.is_sidecar && !is_safe_sidecar_dir(parent)) continue;
        if (c.is_private_cache) {
            if (!ensure_private_dir(parent)) continue;
        } else if (!parent.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(parent, ec);
        }
        if (write_mtp_scorer(c.path, s, d, vocab, fp)) return c.path;
    }
    return {};
}

}  // namespace

bool write_mtp_scorer(const std::string& path, const MtpScorer& s, int d, size_t vocab, uint64_t fingerprint) {
    const uint32_t h[kHeaderWords] = {
        kMagic, (uint32_t)s.rank, (uint32_t)d, (uint32_t)vocab, (uint32_t)fingerprint, (uint32_t)(fingerprint >> 32), 0,
        0};
    const std::array<ByteChunk, 4> chunks = {{{h, sizeof h},
                                              {s.basis_t.data(), s.basis_t.size() * 4},
                                              {s.scale.data(), s.scale.size() * 4},
                                              {s.rows.data(), s.rows.size()}}};
    std::string tmp;
    if (write_private_chunks(path, chunks, tmp) && atomic_replace(tmp, path)) return true;
    if (!tmp.empty()) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
    }
    return false;
}

MtpScorer load_or_make_mtp_scorer(const Gguf& g, const TensorInfo& head, int rank, const std::string& model_path,
                                  const char* file) {
    const int d = (int)head.dims[0];
    const size_t vocab = head.dims[1];
    const size_t rb = head.bytes / head.dims[1];
    const uint64_t fp = head_fingerprint(head.type, head.bytes, vocab, [&](size_t row, uint8_t* dst, size_t n) {
        g.read(head, (uint64_t)row * rb, dst, n);
    });
    char fps[17];
    std::snprintf(fps, sizeof fps, "%016llx", (unsigned long long)fp);
    std::vector<CacheCandidate> candidates;
    if (file) {
        candidates.push_back({file, false, false});
    } else {
        candidates.push_back({model_path + ".mtp-scorer-r" + std::to_string(rank), false, true});
        if (const std::string dir = cache_dir(); !dir.empty())
            candidates.push_back({dir + "/mtp-scorer-r" + std::to_string(rank) + "-" + fps + ".bin", true, false});
    }
    bool stale = false;
    for (const CacheCandidate& c : candidates) {
        if (c.is_sidecar && is_world_writable_dir(std::filesystem::path(c.path).parent_path())) continue;
        MtpScorer s = read_mtp_scorer(c.path, rank, d, vocab, fp);
        if (s.rank != 0) return s;
        stale = stale || std::ifstream(c.path).good();
    }
    if (stale)
        std::fprintf(stderr,
                     "MTP scorer file does not match this head (other model, fingerprint %s, or damaged): "
                     "making it again\n",
                     fps);
    const auto t0 = std::chrono::steady_clock::now();
    MtpScorer s = make_mtp_scorer(g, head, d, vocab, rank);
    const std::string kept = persist_mtp_scorer(candidates, s, d, vocab, fp);
    std::fprintf(stderr, "Initialization: MTP scorer of rank %d in %.2f s%s%s\n", rank,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                 kept.empty() ? ", not kept (no writable folder)" : ", kept in ", kept.c_str());
    return s;
}

}  // namespace tona::backend
