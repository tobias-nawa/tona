// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <string>

#include "core/unit.h"
#include "testing/test_support.h"

namespace in = tona::install;
using namespace tona::test;

namespace {

void test_unit_quote_strips_control_newlines() {
    EXPECT(in::unit_quote("/home/u\nExecStartPre=/bin/evil") == "/home/uExecStartPre=/bin/evil");
    EXPECT(in::unit_quote("/home/u\r\n[Service]\nUser=root") == "/home/u[Service]User=root");
    EXPECT(in::unit_quote("/home/u with space\nExecStartPre=/bin/evil") ==
           "\"/home/u with spaceExecStartPre=/bin/evil\"");
    const std::string with_nul("/home/u\0hidden", 14);
    EXPECT(in::unit_quote(with_nul) == "/home/uhidden");
    EXPECT(in::unit_quote("\r\n") == "\"\"");

    const std::string rendered = in::render_unit("/home/u\nExecStartPre=/bin/evil");
    EXPECT(!rendered.contains("\nExecStartPre="));
    const std::string agent = in::render_agent_unit("/home/u\r\nUser=root");
    EXPECT(!agent.contains("\nUser=root"));
}

}  // namespace

int main() {
    return tona::test::guard("unit", [&] { return run("unit", [&] { test_unit_quote_strips_control_newlines(); }); });
}
