// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The AAC helper process: `tona --tona-aac-helper [--probe] [--lib-dir DIR]... [--any-owner]`. The server starts it
// from its own folder with a clean environment and only stdin, stdout, and /dev/null as stderr. It takes away what it
// does not need (no_new_privs, resource limits, then, once the library is open, a seccomp filter that allows memory
// management, futex, read, write, and exit), then decodes the access units it reads from stdin.
#pragma once

namespace tona::audio::aac {

struct SandboxLimits {
    unsigned long long address_space_bytes = 1ULL << 30;
    unsigned cpu_seconds = 120;
};

// Applies no_new_privs and the resource limits. False when they cannot be set.
bool apply_process_limits(const SandboxLimits& limits);
// Installs the seccomp filter. After this call the process can no longer open files or sockets.
bool install_syscall_filter();

// Entry point of the helper mode; argv as passed to main. `--lib-dir` and `--any-owner` weaken the library checks and
// are accepted only when `test_options` is set, which only the test helper program does.
int aac_helper_main(int argc, char** argv, bool test_options = false);

}  // namespace tona::audio::aac
