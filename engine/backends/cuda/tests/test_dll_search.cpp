// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Search order and refusals of the cuBLASLt path choice on Windows (backends/cuda/win/dll_search.h).
#include "backends/cuda/win/dll_search.h"
#include "testing/test_support.h"

namespace {

using tona::cuda::dll::candidates;
namespace fs = std::filesystem;

#ifdef _WIN32
const fs::path kApp = "C:\\tona\\bin";
const fs::path kCuda = "C:\\cuda";
#else
const fs::path kApp = "/tona/bin";
const fs::path kCuda = "/cuda";
#endif

void test_application_folder_comes_first() {
    const auto c = candidates(kApp, kCuda, {"a.dll", "b.dll"});
    EXPECT(c.size() == 4);
    EXPECT(c[0] == kApp / "a.dll" && c[1] == kApp / "b.dll");
    EXPECT(c[2] == kCuda / "bin" / "a.dll" && c[3] == kCuda / "bin" / "b.dll");
}

void test_unset_or_relative_folders_give_nothing() {
    EXPECT(candidates(kApp, "", {"a.dll"}).size() == 1);
    EXPECT(candidates("", kCuda, {"a.dll"}).size() == 1);
    EXPECT(candidates("", "", {"a.dll"}).empty());
    EXPECT(candidates("bin", "cuda", {"a.dll"}).empty());
    EXPECT(candidates(".", "..", {"a.dll"}).empty());
}

void test_names_with_a_path_are_refused() {
    EXPECT(candidates(kApp, kCuda, {"..\\evil.dll", "../evil.dll", "C:evil.dll", "sub/a.dll", ""}).empty());
}

}  // namespace

int main() {
    test_application_folder_comes_first();
    test_unset_or_relative_folders_give_nothing();
    test_names_with_a_path_are_refused();
    return tona::test::finish("cuda_dll_search");
}
