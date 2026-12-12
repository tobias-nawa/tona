// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "update/install.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <filesystem>
#include <optional>
#include <set>
#include <vector>

#include "update/activate.h"
#include "update/crypto.h"
#include "update/fsutil.h"
#include "update/state.h"

namespace fs = std::filesystem;

namespace tona::update {

namespace {

// Holds an exclusive lock on the install root for the whole run: two tona instances never install at once
class RootLock {
public:
    explicit RootLock(const std::string& path) {
#ifdef _WIN32
        handle_ = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) throw FsError("another update is running");
        BY_HANDLE_FILE_INFORMATION info{};
        if (GetFileInformationByHandle(handle_, &info) == 0 ||
            (info.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)) != 0) {
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
            throw FsError("another update is running");
        }
#else
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd_ < 0 || ::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            if (fd_ >= 0) ::close(fd_);
            throw FsError("another update is running");
        }
#endif
    }
    ~RootLock() {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
#else
        ::close(fd_);
#endif
    }
    RootLock(const RootLock&) = delete;
    RootLock& operator=(const RootLock&) = delete;

private:
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

void clear_staging(const Layout& layout) {
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(layout.staging(), ec)) fs::remove_all(e.path(), ec);
}

// Removes a staging directory when the run ends, whether it succeeded or not
struct StageCleanup {
    fs::path path;
    ~StageCleanup() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

bool remove_link(const fs::path& link) {
    std::error_code ec;
    fs::remove(link, ec);
    if (ec) return false;
    const fs::file_status st = fs::symlink_status(link, ec);
    return !ec && !fs::exists(st);
}

bool rollback_activation(const Layout& layout, const std::string& prev_current, const std::string& prev_previous,
                         const std::string& activated) {
    if (prev_current == activated) return true;
    try {
        if (prev_current.empty()) return remove_link(layout.current());
        set_symlink_atomic("versions/" + prev_current, layout.current().string());
        if (prev_previous.empty()) {
            std::error_code ec;
            fs::remove(layout.previous(), ec);
        } else {
            set_symlink_atomic("versions/" + prev_previous, layout.previous().string());
        }
        return linked_version(layout, "current") == prev_current;
    } catch (const std::exception&) {
        return false;
    }
}

bool is_link_path(const fs::path& p) { return !read_link(p.string()).empty(); }

bool is_real_directory(const fs::path& p) {
    if (is_link_path(p)) return false;
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(p, ec);
    return !ec && fs::is_directory(st);
}

fs::path pick_old_path(const fs::path& dst) {
    fs::path old_path(dst.string() + ".old");
    std::error_code ec;
    fs::remove(old_path, ec);
    ec.clear();
    if (!fs::exists(fs::symlink_status(old_path, ec))) return old_path;
    uint8_t rnd[6];
    random_bytes(rnd, sizeof rnd);
    return fs::path(dst.string() + "." + to_hex(rnd, sizeof rnd) + ".old");
}

void replace_file_in_place(const fs::path& src, const fs::path& dst) {
    std::error_code ec;
    if (!fs::exists(fs::symlink_status(dst, ec))) {
        fs::rename(src, dst, ec);
        if (ec) throw FsError(dst.string() + ": " + ec.message());
        return;
    }
    const fs::path old_path = pick_old_path(dst);
    fs::rename(dst, old_path, ec);
    if (ec) throw FsError(dst.string() + ": " + ec.message());
    fs::rename(src, dst, ec);
    if (ec) {
        std::error_code restore_ec;
        fs::rename(old_path, dst, restore_ec);
        throw FsError(dst.string() + ": " + ec.message());
    }
    // Best-effort cleanup: on Windows a running binary renamed aside stays as *.old until a later run prunes it.
    std::error_code rm_ec;
    fs::remove(old_path, rm_ec);
}

void retire_stale_entry(const fs::path& entry) {
    std::error_code ec;
    if (is_link_path(entry)) {
        fs::remove(entry, ec);
        return;
    }
    if (is_real_directory(entry)) {
        fs::remove_all(entry, ec);
        return;
    }
    fs::remove(entry, ec);
    if (ec && !entry.filename().string().ends_with(".old")) {
        std::error_code mv_ec;
        fs::rename(entry, pick_old_path(entry), mv_ec);
    }
}

void prepare_subdir_target(const fs::path& dst_entry) {
    if (is_real_directory(dst_entry)) return;
    std::error_code ec;
    if (fs::exists(fs::symlink_status(dst_entry, ec))) retire_stale_entry(dst_entry);
    fs::create_directory(dst_entry, ec);
    if (ec) throw FsError(dst_entry.string() + ": " + ec.message());
}

class Installer {
public:
    Installer(const UpdateEnv& env, const Release& rel, const InstallHooks& hooks)
        : env_(env), rel_(rel), m_(rel.manifest), hooks_(hooks) {}

    InstallOutcome run() {
        bool already_installed = false;
        refuse_root();
        ensure_private_root(env_.layout);
        RootLock lock((env_.layout.lock()).string());
        const StateResult st = load_state(env_.layout);
        if (!st.ok) throw FsError(st.error);
        // Verify again under the lock, against the seq as it is now
        const VerifyOutcome v = verify_release(env_, rel_.manifest_text, rel_.signature_text, st.state.seq);
        if (!v.ok) throw FsError(v.error);
        const bool platform_changed =
            !st.state.platform.empty() && !env_.platform.empty() && st.state.platform != env_.platform;
        if (fs::exists(env_.layout.version(m_.version))) prune_old_files(env_.layout.version(m_.version));
        if (fs::exists(env_.layout.version(m_.version)) && !platform_changed) {
            already_installed = true;
        } else {
            stage_and_commit(platform_changed);
        }
        State next = st.state;
        next.seq = std::max(next.seq, m_.seq);
        if (!env_.platform.empty()) next.platform = env_.platform;
        next.available_version.clear();
        next.available_checked_at = 0;
        InstallOutcome out = commit_activation_and_state(env_.layout, m_.version, next);
        out.already_installed = already_installed;
        if (!out.ok) return out;
        prune(env_.layout);
        return out;
    }

private:
    static void refuse_root() {
#ifdef _WIN32
#if defined(TONA_E2E_PUBLIC_KEY) && defined(TONA_RELEASE_BUILD)
#error "TONA_E2E_PUBLIC_KEY must never be set in a release build"
#endif
#ifndef TONA_E2E_PUBLIC_KEY
        // Skipped only in throw-away e2e_cpu.py builds (elevated Windows CI runners); forbidden in TONA_RELEASE builds.
        HANDLE token = nullptr;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token))
            throw FsError("cannot verify process elevation");
        TOKEN_ELEVATION elev{};
        DWORD len = 0;
        const BOOL ok = GetTokenInformation(token, TokenElevation, &elev, sizeof elev, &len);
        CloseHandle(token);
        if (!ok) throw FsError("cannot verify process elevation");
        if (elev.TokenIsElevated != 0) throw FsError("refusing to install as Administrator");
#endif
#else
        if (::geteuid() == 0) throw FsError("refusing to install as root");
#endif
    }

    // A platform without runtime files (macOS) has no shared runtime directory and no lib link
    bool runtime_present() const { return !m_.has_runtime() || fs::exists(env_.layout.runtime(m_.lock_id())); }

    uint64_t bytes_to_download() const {
        uint64_t n = 0;
        for (const ManifestFile& f : m_.files)
            if (f.area == "bin" || !runtime_present()) n += f.size;
        return n;
    }

    void download(const ManifestFile& f, const Dir& target) {
        FileWriter w(target, f.name);
        const FetchRequest req{env_.base.asset_url(m_.version, f.asset), f.size, f.size, 3600};
        const uint64_t before = done_;
        const FetchResult r = fetch(
            env_.fetch, req, [&](const char* d, size_t n) { return w.write(d, n); },
            [&](uint64_t got) {
                done_ = before + got;
                if (hooks_.progress) hooks_.progress(done_, total_);
            });
        if (!r.ok) throw FsError(f.asset + ": " + r.error);
        if (r.sha256 != f.sha256) throw FsError(f.asset + ": hash does not match the manifest");
        w.finish(f.mode);
        if (std::string err = verify_file(target, f.name, f.size, f.sha256); !err.empty()) throw FsError(err);
    }

    // The shared runtime exists already (same ROCm lock): check it instead of downloading it again
    void check_existing_runtime() const {
        if (!m_.has_runtime()) return;
        const Dir rt = Dir::open(env_.layout.runtime(m_.lock_id()).string());
        for (const ManifestFile& f : m_.files) {
            if (f.area != "runtime") continue;
            if (std::string err = verify_file(rt, f.name, f.size, f.sha256); !err.empty())
                throw FsError("installed runtime does not match this release: " + err);
        }
    }

    void write_text(const Dir& dir, const std::string& name, const std::string& text) const {
        FileWriter w(dir, name);
        if (!w.write(text.data(), text.size())) throw FsError("cannot write " + name);
        w.finish(0644);
    }

    void commit_version_dir(const fs::path& stage_path, bool replace_existing) const {
        const fs::path dest = env_.layout.version(m_.version);
        const fs::path src = stage_path / "v";
        std::error_code ec;
        if (!replace_existing || !fs::exists(dest, ec)) {
            rename_noreplace(src.string(), dest.string());
            return;
        }
        const fs::path backup = stage_path / "old-v";
        fs::rename(dest, backup, ec);
        if (!ec) {
            try {
                rename_noreplace(src.string(), dest.string());
                return;
            } catch (...) {
                std::error_code restore_ec;
                fs::rename(backup, dest, restore_ec);
                throw;
            }
        }
        // NTFS refuses to rename a directory containing a running binary (such as tona.exe during a same-version
        // --backend switch on Windows); fall back to in-place replacement with rename-aside *.old files.
        replace_dir_in_place(src, dest);
    }

    void stage_and_commit(bool replace_existing) {
        total_ = bytes_to_download();
        uint8_t rnd[8];
        random_bytes(rnd, sizeof rnd);
        const std::string stage_name = to_hex(rnd, sizeof rnd);
        clear_staging(env_.layout);
        const Dir staging = Dir::open(env_.layout.staging().string());
        const Dir stage = staging.make_subdir(stage_name);
        const fs::path stage_path = env_.layout.staging() / stage_name;
        const StageCleanup cleanup{stage_path};
        const Dir vdir = stage.make_subdir("v");
        const Dir bin = vdir.make_subdir("bin");
        const bool has_runtime = m_.has_runtime();
        const bool need_runtime = has_runtime && !runtime_present();
        std::optional<Dir> rt;
        if (need_runtime) rt = stage.make_subdir("rt");
        for (const ManifestFile& f : m_.files) {
            if (f.area == "bin") {
                download(f, bin);
            } else if (need_runtime) {
                download(f, *rt);
            }
        }
        if (!need_runtime) check_existing_runtime();
        write_text(vdir, "manifest.json", rel_.manifest_text);
        write_text(vdir, "manifest.json.minisig", rel_.signature_text);
        if (has_runtime) {
#ifdef _WIN32
            // NTFS junctions store an absolute target, so point directly at the final runtime path
            vdir.link_dir_child("lib", env_.layout.runtime(m_.lock_id()).string());
#else
            vdir.link_dir_child("lib", "../../runtime/rocm-" + m_.lock_id());
#endif
        }
        if (need_runtime) rename_noreplace((stage_path / "rt").string(), env_.layout.runtime(m_.lock_id()).string());
        commit_version_dir(stage_path, replace_existing);
    }

    const UpdateEnv& env_;
    const Release& rel_;
    const Manifest& m_;
    const InstallHooks& hooks_;
    uint64_t done_ = 0;
    uint64_t total_ = 0;
};

}  // namespace

void prune_old_files(const fs::path& dir) {
    if (!is_real_directory(dir)) return;
    std::error_code ec;
    for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
        const fs::path& p = e.path();
        if (is_real_directory(p)) {
            prune_old_files(p);
        } else if (!is_link_path(p) && p.filename().string().ends_with(".old")) {
            std::error_code rm_ec;
            fs::remove(p, rm_ec);
        }
    }
}

void replace_dir_in_place(const fs::path& src, const fs::path& dest) {
    if (!is_real_directory(src)) throw FsError("staged directory missing: " + src.string());
    if (!is_real_directory(dest)) throw FsError("cannot replace non-directory: " + dest.string());
    std::set<std::string> kept;
    std::error_code ec;
    for (const fs::directory_entry& e : fs::directory_iterator(src, ec)) {
        const fs::path& src_entry = e.path();
        const std::string name = src_entry.filename().string();
        const fs::path dst_entry = dest / name;
        kept.insert(name);
        if (const std::string target = read_link(src_entry.string()); !target.empty()) {
            std::error_code rm_ec;
            if (is_real_directory(dst_entry)) fs::remove_all(dst_entry, rm_ec);
            set_symlink_atomic(target, dst_entry.string());
        } else if (is_real_directory(src_entry)) {
            prepare_subdir_target(dst_entry);
            replace_dir_in_place(src_entry, dst_entry);
        } else {
            std::error_code rm_ec;
            if (is_real_directory(dst_entry)) fs::remove_all(dst_entry, rm_ec);
            replace_file_in_place(src_entry, dst_entry);
        }
    }
    if (ec) throw FsError(src.string() + ": " + ec.message());
    std::vector<fs::path> stale;
    for (const fs::directory_entry& e : fs::directory_iterator(dest, ec)) {
        if (!kept.contains(e.path().filename().string())) stale.push_back(e.path());
    }
    for (const fs::path& p : stale) retire_stale_entry(p);
}

InstallOutcome commit_activation_and_state(const Layout& layout, const std::string& version, const State& next,
                                           const std::function<std::string(const Layout&, const State&)>& writer) {
    InstallOutcome out;
    const std::string prev_current = linked_version(layout, "current");
    const std::string prev_previous = linked_version(layout, "previous");
    activate_version(layout, version);
    const std::string err = writer ? writer(layout, next) : save_state(layout, next);
    if (!err.empty()) {
        if (rollback_activation(layout, prev_current, prev_previous, version)) {
            out.error = err + " (activation rolled back)";
        } else {
            out.activation_changed = true;
            out.error = err + " (rollback failed; current remains on " + version + ")";
        }
        return out;
    }
    out.ok = true;
    return out;
}

InstallOutcome install_release(const UpdateEnv& env, const Release& release, const InstallHooks& hooks) {
    try {
        return Installer(env, release, hooks).run();
    } catch (const std::exception& e) {
        InstallOutcome out;
        out.error = e.what();
        return out;
    }
}

}  // namespace tona::update
