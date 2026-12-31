// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The wizard on an invented machine in a real terminal, for the pseudo-terminal test (test_tui_pty.py): the real event
// loop and the real parsing of the keys, no download. Usage: tui_main amd|mac|nvidia HOME
#include <cstdio>
#include <cstring>
#include <filesystem>

#include "tests/tui/tui_driver.h"

int main(int argc, char** argv) {
    namespace tt = tona::test::tui;
    if (argc != 3) return std::fputs("usage: tui_main amd|mac|nvidia HOME\n", stderr), 2;
    const bool mac = std::strcmp(argv[1], "mac") == 0, nvidia = std::strcmp(argv[1], "nvidia") == 0;
    auto w = tt::make_wizard(mac      ? tt::mac_pc()
                             : nvidia ? tt::nvidia_pc()
                                      : tt::amd_pc(),
                             std::filesystem::path(argv[2]));
    return w->run();
}
