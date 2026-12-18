// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The port probe of the installer tests. Every test executable gets tests/port_guard.cpp from CMakeLists.txt, which
// installs a probe that calls every port free before main runs, so a test never reads the state of the ports of the
// machine it runs on (a Tona server on 8662 would change the wizard's pages). A test that needs other answers calls
// set_port_probe itself and restores this default with use_test_port_probe(), never with set_port_probe({}).
#pragma once

namespace tona::test {

// Installs the default probe: every port is free, each question is counted
void use_test_port_probe();

// Restores the real probe, for the tests of probe_port itself (they open their own listeners on ephemeral ports)
void use_real_port_probe();

// How often the default probe was asked since the program started
int port_probe_calls();

}  // namespace tona::test
