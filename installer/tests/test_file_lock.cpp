// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The lock file of a settings write: removed on release, and still one writer at a time while it comes and goes.
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "core/config.h"
#include "testing/test_support.h"

namespace fs = std::filesystem;
namespace in = tona::install;
using namespace tona::test;

namespace {

void test_lock_file_is_removed_on_release() {
    TempDir dir("file-lock");
    const std::string path = (dir.path() / "tona.conf").string();
    {
        const in::FileLock lock(path);
        EXPECT(lock.held() && fs::exists(path + ".lock"));
    }
    EXPECT(!fs::exists(path + ".lock"));
}

// Writers that read a counter, wait, and write it plus one: any overlap loses an increment. Removing the lock file on
// release must not let a writer that waits on the removed file run beside one that holds the new file.
void test_removal_keeps_writers_apart() {
    TempDir dir("file-lock-race");
    const std::string path = (dir.path() / "counter").string();
    std::ofstream(path) << 0;
    constexpr int kThreads = 4, kRounds = 15;
    std::atomic<int> unlocked{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t)
        threads.emplace_back([&] {
            for (int i = 0; i < kRounds; ++i) {
                const in::FileLock lock(path);
                if (!lock.held()) ++unlocked;
                int n = 0;
                std::ifstream(path) >> n;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                std::ofstream(path) << n + 1;
            }
        });
    for (std::thread& th : threads) th.join();
    int total = 0;
    std::ifstream(path) >> total;
    EXPECT(unlocked == 0);
    EXPECT(total == kThreads * kRounds);
    EXPECT(!fs::exists(path + ".lock"));
}

}  // namespace

int main() {
    return run("file_lock", [] {
        test_lock_file_is_removed_on_release();
        test_removal_keeps_writers_apart();
        return 0;
    });
}
