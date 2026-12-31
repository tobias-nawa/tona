// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// base/parent_watch.h: the server ends with its supervisor, including a supervisor that ended before the watch began.
#include <atomic>
#include <chrono>
#include <string>
#include <thread>

#include "base/parent_watch.h"
#include "testing/test_support.h"

using namespace tona::base;
using std::chrono::milliseconds;

namespace {

#ifndef _WIN32
bool becomes(const std::atomic<int>& v, int want) {
    for (int i = 0; i < 100 && v != want; i++) std::this_thread::sleep_for(milliseconds(20));
    return v == want;
}

void test_writer_closes_after_the_watch_began() {
    int p[2];
    EXPECT(::pipe(p) == 0);
    std::atomic<int> gone{0};
    ParentWatch w(p[0], [&] { gone++; });
    std::this_thread::sleep_for(milliseconds(100));
    EXPECT(gone == 0);  // the supervisor lives
    ::close(p[1]);
    EXPECT(becomes(gone, 1));
    ::close(p[0]);
}

void test_writer_closed_before_the_watch_began() {
    int p[2];
    EXPECT(::pipe(p) == 0);
    ::close(p[1]);  // the supervisor was killed between the fork and the start of the server
    std::atomic<int> gone{0};
    ParentWatch w(p[0], [&] { gone++; });
    EXPECT(becomes(gone, 1));
    ::close(p[0]);
}

void test_destructor_ends_the_watch_without_a_call() {
    int p[2];
    EXPECT(::pipe(p) == 0);
    std::atomic<int> gone{0};
    {
        ParentWatch w(p[0], [&] { gone++; });
    }
    ::close(p[1]);
    std::this_thread::sleep_for(milliseconds(100));
    EXPECT(gone == 0);
    ::close(p[0]);
}

void test_the_variable() {
    unsetenv(kParentPipeEnv);
    EXPECT(parent_pipe_from_env() == -1);
    setenv(kParentPipeEnv, "abc", 1);
    EXPECT(parent_pipe_from_env() == -1);
    setenv(kParentPipeEnv, "1", 1);  // standard output: never ours
    EXPECT(parent_pipe_from_env() == -1);
    setenv(kParentPipeEnv, "999", 1);  // not open
    EXPECT(parent_pipe_from_env() == -1);
    int p[2];
    EXPECT(::pipe(p) == 0);
    setenv(kParentPipeEnv, std::to_string(p[0]).c_str(), 1);
    EXPECT(parent_pipe_from_env() == p[0]);
    unsetenv(kParentPipeEnv);
    ::close(p[0]);
    ::close(p[1]);
}
#endif

}  // namespace

int main() {
    return tona::test::run("parent_watch", [] {
#ifndef _WIN32
        test_writer_closes_after_the_watch_began();
        test_writer_closed_before_the_watch_began();
        test_destructor_ends_the_watch_without_a_call();
        test_the_variable();
#endif
    });
}
