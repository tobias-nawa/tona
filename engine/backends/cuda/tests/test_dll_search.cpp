// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Search order and refusals of the cuBLASLt path choice on Windows (backends/cuda/win/dll_search.h).
#include "backends/cuda/win/dll_search.h"
#include "testing/test_support.h"

namespace {

using tona::cuda::dll::candidates;
namespace fs = std::filesystem;

// Functions, not namespace-scope paths: constructing a path can throw, which a static initializer cannot catch.
#ifdef _WIN32
fs::path app_dir() { return "C:\\tona\\bin"; }
fs::path cuda_dir() { return "C:\\cuda"; }
#else
fs::path app_dir() { return "/tona/bin"; }
fs::path cuda_dir() { return "/cuda"; }
#endif

void test_application_folder_comes_first() {
    const auto c = candidates(app_dir(), cuda_dir(), {"a.dll", "b.dll"});
    EXPECT(c.size() == 4);
    EXPECT(c[0] == app_dir() / "a.dll" && c[1] == app_dir() / "b.dll");
    EXPECT(c[2] == cuda_dir() / "bin" / "a.dll" && c[3] == cuda_dir() / "bin" / "b.dll");
}

void test_unset_or_relative_folders_give_nothing() {
    EXPECT(candidates(app_dir(), "", {"a.dll"}).size() == 1);
    EXPECT(candidates("", cuda_dir(), {"a.dll"}).size() == 1);
    EXPECT(candidates("", "", {"a.dll"}).empty());
    EXPECT(candidates("bin", "cuda", {"a.dll"}).empty());
    EXPECT(candidates(".", "..", {"a.dll"}).empty());
}

void test_names_with_a_path_are_refused() {
    EXPECT(candidates(app_dir(), cuda_dir(), {"..\\evil.dll", "../evil.dll", "C:evil.dll", "sub/a.dll", ""}).empty());
}

}  // namespace

int main() {
    test_application_folder_comes_first();
    test_unset_or_relative_folders_give_nothing();
    test_names_with_a_path_are_refused();
    return tona::test::finish("cuda_dll_search");
}
