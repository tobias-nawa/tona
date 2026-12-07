// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Windows implementation of update/fsutil.h: reparse-safe directory operations, CREATE_NEW writes, and NTFS
// directory junctions (IO_REPARSE_TAG_MOUNT_POINT) so unprivileged users work without Admin or Developer Mode.
#include <windows.h>
#include <winioctl.h>

#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "update/crypto.h"
#include "update/fsutil.h"

namespace fs = std::filesystem;

namespace tona::update {

namespace {

constexpr size_t kReparseHeaderBytes = 8;
constexpr size_t kMountPointHeaderBytes = 8;
constexpr size_t kSymlinkHeaderBytes = 12;

struct MountPointReparseBuffer {
    ULONG ReparseTag;
    USHORT ReparseDataLength;
    USHORT Reserved;
    USHORT SubstituteNameOffset;
    USHORT SubstituteNameLength;
    USHORT PrintNameOffset;
    USHORT PrintNameLength;
    WCHAR PathBuffer[1];
};

struct SymlinkReparseBuffer {
    ULONG ReparseTag;
    USHORT ReparseDataLength;
    USHORT Reserved;
    USHORT SubstituteNameOffset;
    USHORT SubstituteNameLength;
    USHORT PrintNameOffset;
    USHORT PrintNameLength;
    ULONG Flags;
    WCHAR PathBuffer[1];
};

[[noreturn]] void fail_win(const std::string& what) {
    throw FsError(what + ": error " + std::to_string(GetLastError()));
}

bool is_real_dir(const fs::path& p) {
    const DWORD attr = GetFileAttributesW(p.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0 &&
           (attr & FILE_ATTRIBUTE_REPARSE_POINT) == 0;
}

bool is_reparse_point(const fs::path& p) {
    const DWORD attr = GetFileAttributesW(p.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
}

// Resolves a link target against link_path's parent so NTFS junctions store an absolute target path
std::wstring resolve_junction_target(const fs::path& link_path, const std::string& target) {
    const fs::path t(target);
    fs::path abs = t.is_absolute() ? t : fs::absolute(link_path.parent_path()) / t;
    abs = abs.lexically_normal();
    std::wstring w = abs.native();
    while (w.size() > 3 && (w.back() == L'\\' || w.back() == L'/')) w.pop_back();
    return w;
}

bool apply_junction_reparse(HANDLE h, const std::wstring& target_wide) {
    const std::wstring sub = L"\\??\\" + target_wide;
    const size_t sub_bytes = sub.size() * sizeof(WCHAR);
    const size_t print_bytes = target_wide.size() * sizeof(WCHAR);
    const size_t data_len = kMountPointHeaderBytes + sub_bytes + sizeof(WCHAR) + print_bytes + sizeof(WCHAR);
    std::vector<uint8_t> buf(kReparseHeaderBytes + data_len, 0);
    auto* rb = reinterpret_cast<MountPointReparseBuffer*>(buf.data());
    rb->ReparseTag = IO_REPARSE_TAG_MOUNT_POINT;
    rb->ReparseDataLength = static_cast<USHORT>(data_len);
    rb->SubstituteNameOffset = 0;
    rb->SubstituteNameLength = static_cast<USHORT>(sub_bytes);
    rb->PrintNameOffset = static_cast<USHORT>(sub_bytes + sizeof(WCHAR));
    rb->PrintNameLength = static_cast<USHORT>(print_bytes);
    std::memcpy(rb->PathBuffer, sub.data(), sub_bytes);
    std::memcpy(reinterpret_cast<uint8_t*>(rb->PathBuffer) + rb->PrintNameOffset, target_wide.data(), print_bytes);
    DWORD returned = 0;
    return DeviceIoControl(h, FSCTL_SET_REPARSE_POINT, buf.data(), static_cast<DWORD>(buf.size()), nullptr, 0,
                           &returned, nullptr) != 0;
}

void create_junction_at(const fs::path& link_path, const std::wstring& target_wide) {
    if (!CreateDirectoryW(link_path.c_str(), nullptr)) fail_win("create junction dir " + link_path.string());
    HANDLE h = CreateFileW(link_path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        RemoveDirectoryW(link_path.c_str());
        fail_win("open junction " + link_path.string());
    }
    const bool ok = apply_junction_reparse(h, target_wide);
    const DWORD err = GetLastError();
    CloseHandle(h);
    if (!ok) {
        RemoveDirectoryW(link_path.c_str());
        SetLastError(err);
        fail_win("set junction " + link_path.string());
    }
}

std::wstring extract_reparse_target(const uint8_t* data, DWORD size) {
    if (size < kReparseHeaderBytes + kMountPointHeaderBytes) return {};
    ULONG tag = 0;
    std::memcpy(&tag, data, sizeof tag);
    USHORT off = 0, len = 0;
    const uint8_t* path_base = nullptr;
    if (tag == IO_REPARSE_TAG_MOUNT_POINT) {
        const auto* rb = reinterpret_cast<const MountPointReparseBuffer*>(data);
        off = rb->SubstituteNameOffset;
        len = rb->SubstituteNameLength;
        path_base = reinterpret_cast<const uint8_t*>(rb->PathBuffer);
    } else if (tag == IO_REPARSE_TAG_SYMLINK && size >= kReparseHeaderBytes + kSymlinkHeaderBytes) {
        const auto* rb = reinterpret_cast<const SymlinkReparseBuffer*>(data);
        off = rb->SubstituteNameOffset;
        len = rb->SubstituteNameLength;
        path_base = reinterpret_cast<const uint8_t*>(rb->PathBuffer);
    } else {
        return {};
    }
    const size_t base_off = static_cast<size_t>(path_base - data);
    if (base_off + off + len > size) return {};
    std::wstring out(len / sizeof(WCHAR), L'\0');
    std::memcpy(out.data(), path_base + off, out.size() * sizeof(WCHAR));
    if (out.starts_with(L"\\??\\")) out.erase(0, 4);
    return out;
}

std::string normalize_relative(const fs::path& target, const fs::path& parent) {
    std::string t = target.lexically_normal().generic_string();
    std::string p = fs::absolute(parent).lexically_normal().generic_string();
    if (t.size() >= 2 && p.size() >= 2 && t[1] == ':' && p[1] == ':' &&
        std::tolower(static_cast<unsigned char>(t[0])) == std::tolower(static_cast<unsigned char>(p[0])))
        t[0] = p[0];
    const fs::path rel = fs::path(t).lexically_relative(fs::path(p));
    return rel.empty() ? t : rel.generic_string();
}

}  // namespace

Dir Dir::open(const std::string& path) {
    const fs::path p(path);
    if (!is_real_dir(p)) throw FsError("cannot open directory " + path);
    return Dir(p);
}

Dir Dir::open_subdir(const std::string& name) const { return Dir::open((path_ / name).string()); }

Dir Dir::make_subdir(const std::string& name) const {
    const fs::path sub = path_ / name;
    if (!CreateDirectoryW(sub.c_str(), nullptr)) fail_win("cannot create directory " + name);
    return Dir(sub);
}

bool Dir::rename_child(const std::string& from, const std::string& to) const {
    return MoveFileExW((path_ / from).c_str(), (path_ / to).c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
}

void Dir::unlink_child(const std::string& name) const { DeleteFileW((path_ / name).c_str()); }

void Dir::link_dir_child(const std::string& name, const std::string& target) const {
    const fs::path link_path = path_ / name;
    create_junction_at(link_path, resolve_junction_target(link_path, target));
}

FileWriter::FileWriter(const Dir& dir, const std::string& name) {
    const fs::path p = dir.path() / name;
    HANDLE h = CreateFileW(p.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) fail_win("cannot create " + name);
    handle_ = h;
}

FileWriter::~FileWriter() {
    if (handle_) CloseHandle(static_cast<HANDLE>(handle_));
}

bool FileWriter::write(const char* data, size_t n) const {
    HANDLE h = static_cast<HANDLE>(handle_);
    while (n > 0) {
        const DWORD chunk = n > 0x7fffffffU ? 0x7fffffffU : static_cast<DWORD>(n);
        DWORD written = 0;
        if (!WriteFile(h, data, chunk, &written, nullptr) || written == 0) return false;
        data += written;
        n -= written;
    }
    return true;
}

void FileWriter::finish(int mode) {
    (void)mode;
    HANDLE h = static_cast<HANDLE>(handle_);
    if (!FlushFileBuffers(h)) fail_win("FlushFileBuffers");
    handle_ = nullptr;
    if (!CloseHandle(h)) fail_win("CloseHandle");
}

std::string verify_file(const Dir& dir, const std::string& name, uint64_t size, const std::string& sha256_hex) {
    const fs::path p = dir.path() / name;
    const DWORD attr = GetFileAttributesW(p.c_str());
    if (attr == INVALID_FILE_ATTRIBUTES) return name + ": cannot be opened";
    if ((attr & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0)
        return name + ": not a regular file of the expected size";
    HANDLE h = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) return name + ": cannot be opened";
    BY_HANDLE_FILE_INFORMATION info{};
    std::string error;
    const bool stat_ok = GetFileInformationByHandle(h, &info) != 0;
    const uint64_t got_size = (static_cast<uint64_t>(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
    if (!stat_ok || (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0 ||
        got_size != size) {
        error = name + ": not a regular file of the expected size";
    } else {
        Sha256 hash;
        std::vector<char> buf(1 << 20);
        for (DWORD got = 0; ReadFile(h, buf.data(), static_cast<DWORD>(buf.size()), &got, nullptr);) {
            if (got == 0) break;
            hash.update(buf.data(), got);
        }
        const auto digest = hash.finish();
        if (to_hex(digest.data(), digest.size()) != sha256_hex) error = name + ": hash mismatch";
    }
    CloseHandle(h);
    return error;
}

void set_symlink_atomic(const std::string& target, const std::string& link_path) {
    const fs::path link(link_path);
    const std::wstring target_wide = resolve_junction_target(link, target);
    // NTFS replaces a junction's reparse data atomically in place via FSCTL_SET_REPARSE_POINT
    if (is_reparse_point(link)) {
        HANDLE h =
            CreateFileW(link.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                        OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        if (h == INVALID_HANDLE_VALUE) fail_win("open junction " + link_path);
        const bool ok = apply_junction_reparse(h, target_wide);
        const DWORD err = GetLastError();
        CloseHandle(h);
        if (!ok) {
            SetLastError(err);
            fail_win("update junction " + link_path);
        }
        return;
    }
    uint8_t rnd[6];
    random_bytes(rnd, sizeof rnd);
    const fs::path tmp(link_path + ".tmp-" + to_hex(rnd, sizeof rnd));
    create_junction_at(tmp, target_wide);
    if (!MoveFileExW(tmp.c_str(), link.c_str(), 0)) {
        const DWORD err = GetLastError();
        RemoveDirectoryW(tmp.c_str());
        SetLastError(err);
        fail_win("rename " + tmp.string());
    }
}

std::string read_link(const std::string& link_path) {
    const fs::path link(link_path);
    if (!is_reparse_point(link)) return {};
    HANDLE h = CreateFileW(link.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) return {};
    std::vector<uint8_t> buf(MAXIMUM_REPARSE_DATA_BUFFER_SIZE);
    DWORD bytes = 0;
    const bool ok = DeviceIoControl(h, FSCTL_GET_REPARSE_POINT, nullptr, 0, buf.data(), static_cast<DWORD>(buf.size()),
                                    &bytes, nullptr) != 0;
    CloseHandle(h);
    if (!ok) return {};
    const std::wstring target = extract_reparse_target(buf.data(), bytes);
    if (target.empty()) return {};
    return normalize_relative(fs::path(target), link.parent_path());
}

void fsync_dir(const Dir&) {}

void rename_noreplace(const std::string& from, const std::string& to) {
    if (!MoveFileExW(fs::path(from).c_str(), fs::path(to).c_str(), 0)) fail_win("rename " + from + " to " + to);
}

void ensure_private_root(const Layout& layout) {
    std::error_code ec;
    if (!fs::exists(layout.root, ec)) {
        fs::create_directories(layout.root, ec);
        if (ec) throw FsError("cannot create " + layout.root.string() + ": " + ec.message());
    }
    if (!is_real_dir(layout.root)) throw FsError("install root is not a directory");
    for (const fs::path& sub : {layout.versions(), layout.runtime_parent(), layout.staging()}) {
        if (!CreateDirectoryW(sub.c_str(), nullptr) && GetLastError() != ERROR_ALREADY_EXISTS)
            throw FsError("cannot create " + sub.string());
    }
}

}  // namespace tona::update
