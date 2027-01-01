// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "port_guard.h"

#include <atomic>

#include "core/service/port.h"

namespace tona::test {

namespace {

std::atomic<int> g_calls{0};

// Runs before main in every test executable that CMakeLists.txt adds this file to
struct Installer {
    Installer() noexcept { use_test_port_probe(); }
};
const Installer g_installed;

}  // namespace

void use_test_port_probe() {
    install::set_port_probe([](int) {
        g_calls++;
        return install::PortState::Free;
    });
}

void use_real_port_probe() { install::set_port_probe({}); }

int port_probe_calls() { return g_calls.load(); }

}  // namespace tona::test
