// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "base/project_key.h"

#include <algorithm>
#include <cctype>
#include <fstream>

#include "base/sha256.h"

namespace tona::base {

namespace fs = std::filesystem;

namespace {

constexpr size_t kGitFileMax = 4096;
constexpr size_t kKeyDigits = 16;

std::string read_small(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::string s(kGitFileMax, '\0');
    in.read(s.data(), static_cast<std::streamsize>(s.size()));
    s.resize(static_cast<size_t>(in.gcount()));
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

// `.git` as a file ("gitdir: <path>") belongs to a linked worktree or a submodule. A worktree's git folder names the
// common folder of the repository in `commondir`; the root is the folder that holds that common `.git`.
fs::path root_from_git_file(const fs::path& dir) {
    const std::string text = read_small(dir / ".git");
    if (!text.starts_with("gitdir:")) return dir;
    std::string target = text.substr(7);
    target.erase(0, target.find_first_not_of(' '));
    fs::path gitdir = fs::path(target);
    if (gitdir.is_relative()) gitdir = dir / gitdir;
    std::error_code ec;
    const fs::path common_file = gitdir / "commondir";
    if (!fs::is_regular_file(common_file, ec)) return dir;  // a submodule is a project of its own
    fs::path common = fs::path(read_small(common_file));
    if (common.is_relative()) common = gitdir / common;
    common = fs::weakly_canonical(common, ec);
    if (ec) return dir;
    return common.filename() == ".git" ? common.parent_path() : common;
}

}  // namespace

fs::path project_root(const fs::path& dir) {
    std::error_code ec;
    fs::path start = fs::weakly_canonical(fs::absolute(dir, ec), ec);
    if (ec || start.empty()) start = dir.lexically_normal();
    for (fs::path p = start;; p = p.parent_path()) {
        const fs::path git = p / ".git";
        if (fs::is_directory(git, ec)) return p;
        if (fs::is_regular_file(git, ec)) return root_from_git_file(p);
        if (!p.has_parent_path() || p.parent_path() == p) break;
    }
    return start;
}

std::string project_key_for(const fs::path& root) {
    std::string text = root.generic_string();
    while (text.size() > 1 && text.back() == '/') text.pop_back();
#ifdef _WIN32
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return std::tolower(c); });
#endif
    Sha256 sha;
    sha.update(std::string_view("tona-project-key-v1", 19));
    sha.update("\0", 1);
    sha.update(text);
    return sha256_hex(sha.finish()).substr(0, kKeyDigits);
}

ProjectId project_identity(const fs::path& dir) {
    const fs::path root = project_root(dir);
    ProjectId id;
    id.key = project_key_for(root);
    id.name = root.filename().string();
    id.path = root.string();
    return id;
}

bool valid_project_key(std::string_view key) {
    return key.size() == kKeyDigits &&
           std::all_of(key.begin(), key.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

}  // namespace tona::base
