// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The server of the background test (test_background.cpp): does nothing for N seconds, like `sleep N`. A program of our
// own, because a copy of a system binary is ended at its start on recent macOS (a platform binary loses its status in a
// copy), and a copy is needed: the process must carry the name tona-server.
#include <chrono>
#include <cstdlib>
#include <thread>

int main(int argc, char** argv) {
    const long seconds = argc > 1 ? std::strtol(argv[1], nullptr, 10) : 30;
    std::this_thread::sleep_for(std::chrono::seconds(seconds));
    return 0;
}
