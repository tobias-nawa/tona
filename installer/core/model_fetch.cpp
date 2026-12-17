// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/model_fetch.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/stat.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <vector>

#include "base/json_safe.h"
#include "base/sha256.h"
#include "core/config.h"
#include "core/licence.h"
#include "core/policy/use_policy.h"
#include "core/progress.h"
#include "core/space.h"
#include "nlohmann/json.hpp"
#include "offer/offer.h"

namespace fs = std::filesystem;

namespace tona::install {

namespace {

constexpr size_t kChunk = 16 << 20;
constexpr size_t kMaxMarkBytes = size_t(64) << 10;  // 64 KiB cap on .sha256ok sidecar JSON
constexpr int kTransferSeconds = 24 * 3600;         // 29 GB on a slow line; a stall is caught by the read timeout
constexpr const char* kGatedMark = "gated:";        // download_rest -> fetch_file: "gated:<status>", never retried

// Bytes of the whole model per phase, for the progress of the screen: `base` is what earlier files already contributed
struct Totals {
    std::string label;  // the file in the log and in errors: the model name, not a file name on disk
    uint64_t dl_base = 0, dl_total = 0, vf_base = 0, vf_total = 0;
};

fs::path mark_of(const fs::path& file) {
    fs::path p = file;
    p += ".sha256ok";
    return p;
}

nlohmann::json mark_value(const fs::path& resolved, const ModelFile& want) {
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA fad{};
    if (!GetFileAttributesExW(resolved.c_str(), GetFileExInfoStandard, &fad)) return nullptr;
    const uint64_t size = (static_cast<uint64_t>(fad.nFileSizeHigh) << 32) | fad.nFileSizeLow;
    const uint64_t ft =
        (static_cast<uint64_t>(fad.ftLastWriteTime.dwHighDateTime) << 32) | fad.ftLastWriteTime.dwLowDateTime;
    constexpr uint64_t kUnixEpoch100ns = 116444736000000000ULL;
    const int64_t mtime_ns = ft >= kUnixEpoch100ns ? static_cast<int64_t>((ft - kUnixEpoch100ns) * 100) : 0;
    return {{"size", static_cast<int64_t>(size)}, {"mtime_ns", mtime_ns}, {"sha256", want.sha256}};
#else
    struct stat st{};
    if (::stat(resolved.c_str(), &st) != 0) return nullptr;
#ifdef __APPLE__
    const timespec& mt = st.st_mtimespec;
#else
    const timespec& mt = st.st_mtim;
#endif
    const int64_t mtime_ns = static_cast<int64_t>(mt.tv_sec) * 1000000000 + mt.tv_nsec;
    return {{"size", static_cast<int64_t>(st.st_size)}, {"mtime_ns", mtime_ns}, {"sha256", want.sha256}};
#endif
}

// Hashes the file once and writes the mark (next to `marked`, which may be a link to `file`)
bool verify_and_mark(const fs::path& file, const fs::path& marked, const ModelFile& want, const LineFn& out,
                     Totals& tot) {
    std::error_code ec;
    const fs::path resolved = fs::canonical(file, ec);
    if (ec || fs::file_size(resolved, ec) != want.size) return false;
    out("  verifying SHA-256 of " + tot.label);
    const auto step = [&](uint64_t n) { report_progress({Phase::Verify, tot.vf_base + n, tot.vf_total}); };
    if (sha256_of_file(resolved, step) != want.sha256) return false;
    tot.vf_base += want.size;
    const fs::path mark = mark_of(marked);
    const fs::path mark_tmp = unique_tmp_path(mark.string());  // a second downloader must not share the name
    {
        std::ofstream mf(mark_tmp, std::ios::binary | std::ios::trunc);
        mf << mark_value(resolved, want).dump();
        mf.flush();
        mf.close();
        if (!mf) {
            fs::remove(mark_tmp, ec);
            return false;
        }
    }
    fs::rename(mark_tmp, mark, ec);
    if (ec) {
        fs::remove(mark_tmp, ec);
        return false;
    }
    return true;
}

uint64_t part_file_size(const fs::path& part) {
    std::error_code ec;
    if (!fs::exists(part, ec) || ec) return 0;
    const uint64_t sz = fs::file_size(part, ec);
    return ec ? 0 : sz;
}

bool should_discard_part(uint64_t have, const update::FetchResult& r) {
    return !r.ok && have > 0 && (r.range_rejected || r.status == 200 || r.status == 416);
}

// Reads from `have` on into the .part file; returns an error text, empty when the file is complete
std::string download_rest(const ModelSource& src, const std::string& url, const fs::path& part, const ModelFile& f,
                          const LineFn& out, const Totals& tot) {
    std::error_code ec;
    uint64_t have = part_file_size(part);
    if (have > f.size) fs::remove(part, ec), have = 0;
    if (have == f.size) return "";
    std::ofstream file(part, std::ios::binary | std::ios::app);
    if (!file) return "cannot write " + part.string();
    update::FetchRequest req{url, 0, f.size - have, kTransferSeconds, have, src.token};
    int shown = -1;
    const auto r = update::fetch(
        src.fetch, req,
        [&](const char* d, size_t n) { return static_cast<bool>(file.write(d, static_cast<std::streamsize>(n))); },
        [&](uint64_t so_far) {
            report_progress({Phase::Download, tot.dl_base + have + so_far, tot.dl_total});
            const int pct = static_cast<int>((have + so_far) * 50 / f.size);  // a line per 2 %
            if (pct == shown) return;
            shown = pct;
            out(std::format("  {}: {} / {}", tot.label, size_text(static_cast<double>(have + so_far)),
                            size_text(static_cast<double>(f.size))));
        });
    file.flush();
    const bool write_ok = static_cast<bool>(file);
    file.close();
    if (should_discard_part(have, r)) {
        // Server rejected Range (200 full body, 416 Range Not Satisfiable, or mismatched Content-Range): drop the stale
        // .part file so the next attempt restarts cleanly from byte 0.
        std::error_code rm_ec;
        fs::remove(part, rm_ec);
    }
    if (!r.ok && is_gate_status(r.status)) return kGatedMark + std::to_string(r.status);
    if (!r.ok) return r.error;
    return write_ok && !file.fail() ? "" : "cannot write " + part.string();
}

// What the lines of the log and the errors call a file: the model by its name, not the file on disk
std::string file_label(const CatalogEntry& e, const ModelFile& f) {
    const offer::ModelCard* card = offer::model_card(e.id);
    const std::string name = card ? card->name : e.title;
    if (e.files.size() < 2) return name;
    const auto at = std::ranges::find_if(e.files, [&](const ModelFile& x) { return x.name() == f.name(); });
    return std::format("{} (file {} of {})", name, (at - e.files.begin()) + 1, e.files.size());
}

std::string fetch_file(const CatalogEntry& e, const ModelFile& f, const fs::path& dir, const ModelSource& src,
                       const LineFn& out, Totals& tot) {
    const fs::path dest = dir / f.name();
    fs::path part = dest;
    part += ".part";
    const std::string url = model_url(src, e, f);
    std::string err;
    for (int attempt = 1; attempt <= src.attempts; attempt++) {
        const bool has_part = part_file_size(part) > 0;
        out(std::format("fetching {} ({}){}", tot.label, size_text(static_cast<double>(f.size)),
                        attempt > 1 ? (has_part ? ", resuming" : ", retrying from start") : ""));
        err = download_rest(src, url, part, f, out, tot);
        if (err.empty()) break;
        if (err.starts_with(kGatedMark))
            return gated_message(hub_page(src.base, e), std::stoi(err.substr(std::string(kGatedMark).size())),
                                 !src.token.empty());
        out("  interrupted: " + err);
        if (src.fetch.cancel && src.fetch.cancel->load()) break;  // asked to stop: no further attempt
    }
    if (!err.empty()) return tot.label + ": " + err;
    std::error_code ec;
    tot.dl_base += f.size;
    if (!verify_and_mark(part, part, f, out, tot)) {
        fs::remove(part, ec);
        return tot.label + ": size or SHA-256 does not match the pinned revision (the partial file was removed)";
    }
    fs::rename(part, dest, ec);
    if (ec) return tot.label + ": " + ec.message();
    fs::rename(mark_of(part), mark_of(dest), ec);  // the mark was made for the .part name; same file, same bytes
    return ec ? tot.label + ": " + ec.message() : "";
}

std::string link_file(const ModelFile& f, const fs::path& src, const fs::path& dest, const LineFn& out, Totals& tot) {
    if (!verify_and_mark(src, dest, f, out, tot)) return src.string() + ": does not match the pinned revision";
    std::error_code ec;
    fs::remove(dest, ec);
    const fs::path real = fs::canonical(src);
#ifdef _WIN32
    // File symlinks on Windows require elevation or Developer Mode; hard-link on the same volume, else copy
    fs::create_hard_link(real, dest, ec);
    if (ec) {
        ec.clear();
        fs::copy_file(real, dest, fs::copy_options::overwrite_existing, ec);
    }
#else
    fs::create_symlink(real, dest, ec);
#endif
    if (ec) return dest.string() + ": " + ec.message();
    out("linked  " + tot.label + " -> " + real.string());
    return "";
}

uint64_t missing_bytes(const CatalogEntry& e, const fs::path& dir) {
    uint64_t need = 0;
    for (const ModelFile& f : e.files) {
        if (file_marked_verified(dir / f.name(), f)) continue;
        fs::path part = dir / f.name();
        part += ".part";
        const uint64_t have = part_file_size(part);
        need += f.size - std::min(have, f.size);
    }
    return need;
}

// Every file not yet marked is hashed once; one not on disk (and not in `from_dir`) is downloaded first
Totals totals_of(const CatalogEntry& e, const fs::path& dir, const std::string& from_dir) {
    Totals t;
    std::error_code ec;
    for (const ModelFile& f : e.files) {
        if (file_marked_verified(dir / f.name(), f)) continue;
        t.vf_total += f.size;
        const fs::path a = fs::path(from_dir) / f.name(), b = fs::path(from_dir) / f.source_name();
        const bool local =
            fs::exists(dir / f.name(), ec) || (!from_dir.empty() && (fs::exists(a, ec) || fs::exists(b, ec)));
        if (!local) t.dl_total += f.size;
    }
    return t;
}

}  // namespace

std::string hf_token_from_env() {
    const char* t = std::getenv("HF_TOKEN");
    return t ? t : "";
}

std::string default_model_base() {
#ifdef TONA_E2E_PUBLIC_KEY
    if (const char* b = std::getenv("TONA_E2E_MODEL_BASE"); b && *b) return b;
#endif
    return "https://huggingface.co";
}

update::FetchConfig default_model_fetch() {
    update::FetchConfig c;
#ifdef TONA_E2E_PUBLIC_KEY
    c.allow_http_loopback = default_model_base().starts_with("http://127.0.0.1");
#endif
    return c;
}

std::string model_url(const ModelSource& src, const CatalogEntry& e, const ModelFile& f) {
    return src.base + "/" + e.repo_of(f) + "/resolve/" + e.revision_of(f) + "/" + f.path;
}

std::string sha256_of_file(const fs::path& file, const std::function<void(uint64_t)>& on_bytes) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return {};
    tona::Sha256 h;
    std::vector<char> buf(kChunk);
    uint64_t hashed = 0;
    while (in.read(buf.data(), static_cast<std::streamsize>(buf.size())) || in.gcount() > 0) {
        h.update(buf.data(), static_cast<size_t>(in.gcount()));
        hashed += static_cast<uint64_t>(in.gcount());
        if (on_bytes) on_bytes(hashed);
    }
    return tona::sha256_hex(h.finish());
}

bool file_marked_verified(const fs::path& file, const ModelFile& want) {
    std::error_code ec;
    const fs::path resolved = fs::canonical(file, ec);
    if (ec) return false;
    const fs::path mark = mark_of(file);
    if (!fs::is_regular_file(mark, ec) || ec) return false;
    std::ifstream in(mark, std::ios::binary);
    if (!in) return false;
    std::string raw(kMaxMarkBytes + 1, '\0');
    in.read(raw.data(), static_cast<std::streamsize>(raw.size()));
    const size_t n = static_cast<size_t>(in.gcount());
    if (in.bad() || n > kMaxMarkBytes) return false;
    raw.resize(n);
    const auto got = tona::safe_json_parse(raw);
    return !got.is_discarded() && got == mark_value(resolved, want);
}

std::string fetch_model(const CatalogEntry& e, const std::string& models_dir, const ModelSource& src,
                        const std::string& from_dir, const LineFn& out) {
    if (!pinned(e)) return e.id + ": not published yet (no pinned repository and revision in this installer)";
    if (const std::string refused = policy_gate(e, use_policy_of(e), models_dir, src); !refused.empty()) return refused;
    const fs::path dir = model_dir(models_dir, e);
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) return dir.string() + ": " + ec.message();
    const uint64_t need = missing_bytes(e, dir);
    const fs::space_info sp = fs::space(dir, ec);
    if (!ec && sp.available < need + kBufferBytes)  // the buffer stays free: a full drive must never happen
        return std::format("not enough free space in {}: {} needed, and {} must stay free", dir.string(),
                           size_text(static_cast<double>(need)), size_text(static_cast<double>(kBufferBytes)));
    store_licence(e, dir, src, licence_of(e), out);  // first: the licence is on disk before the first byte of a model
    Totals tot = totals_of(e, dir, from_dir);
    for (const ModelFile& f : e.files) {
        const fs::path dest = dir / f.name();
        tot.label = file_label(e, f);
        if (file_marked_verified(dest, f) ||
            (fs::exists(dest, ec) && !ec && verify_and_mark(dest, dest, f, out, tot))) {
            out("ok      " + tot.label);
            continue;
        }
        // an existing download may carry the name on disk or the name in its repository
        fs::path from = fs::path(from_dir) / f.name();
        if (!fs::exists(from, ec)) from = fs::path(from_dir) / f.source_name();
        const std::string err = !from_dir.empty() && fs::exists(from, ec) ? link_file(f, from, dest, out, tot)
                                                                          : fetch_file(e, f, dir, src, out, tot);
        if (!err.empty()) return err;
    }
    return "";
}

}  // namespace tona::install
