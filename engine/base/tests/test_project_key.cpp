// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Project key (#1642): subfolders and linked worktrees of one repository are one project; the key is found by reading
// `.git`, and only the 16 hex digits form can reach a file name.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include "base/project_key.h"

namespace {

namespace fs = std::filesystem;
using namespace tona::base;

void require(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr)

void write(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text;
}

void test_repository_and_subfolders(const fs::path& base) {
    const fs::path repo = base / "repo";
    fs::create_directories(repo / ".git");
    fs::create_directories(repo / "src" / "deep");
    const ProjectId a = project_identity(repo);
    const ProjectId b = project_identity(repo / "src" / "deep");
    CHECK(a.key == b.key);
    CHECK(valid_project_key(a.key));
    CHECK(a.name == "repo");
    CHECK(fs::path(a.path).filename() == "repo");
}

void test_worktree_shares_the_key(const fs::path& base) {
    const fs::path main = base / "main-checkout";
    fs::create_directories(main / ".git" / "worktrees" / "wt");
    write(main / ".git" / "worktrees" / "wt" / "commondir", "../..\n");
    const fs::path wt = base / "linked";
    write(wt / ".git", "gitdir: " + (main / ".git" / "worktrees" / "wt").string() + "\n");
    CHECK(project_identity(wt).key == project_identity(main).key);
    // A submodule has no commondir: a project of its own
    const fs::path sub = base / "sub";
    fs::create_directories(main / ".git" / "modules" / "sub");
    write(sub / ".git", "gitdir: " + (main / ".git" / "modules" / "sub").string() + "\n");
    CHECK(project_identity(sub).key != project_identity(main).key);
}

void test_without_git(const fs::path& base) {
    const fs::path plain = base / "plain" / "inner";
    fs::create_directories(plain);
    const ProjectId id = project_identity(plain);
    CHECK(fs::path(id.path).filename() == "inner");
    CHECK(id.key != project_identity(base / "plain").key);
    CHECK(project_identity(plain).key == id.key);  // stable
}

void test_valid_key() {
    CHECK(valid_project_key("0123456789abcdef"));
    CHECK(!valid_project_key("0123456789ABCDEF"));
    CHECK(!valid_project_key("0123456789abcde"));
    CHECK(!valid_project_key("../../etc/passwd0"));
    CHECK(!valid_project_key("0123456789abcdeg"));
    CHECK(!valid_project_key(""));
}

}  // namespace

int main() {
    const fs::path base =
        fs::temp_directory_path() /
        ("tona-project-key-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(base);
    test_repository_and_subfolders(base);
    test_worktree_shares_the_key(base);
    test_without_git(base);
    test_valid_key();
    std::error_code ec;
    fs::remove_all(base, ec);
    std::printf("project key tests passed\n");
    return 0;
}
