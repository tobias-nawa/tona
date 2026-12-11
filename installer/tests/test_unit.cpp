// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <filesystem>
#include <fstream>
#include <string>

#include "core/flow.h"
#include "core/port.h"
#include "core/start.h"
#include "core/unit.h"
#include "testing/test_support.h"

namespace fs = std::filesystem;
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

void test_make_start_port_autoselect() {
    TempDir dir("start-port");
    in::Target t;
    t.release = true;
    t.root = (dir.path() / "root").string();
    t.models_dir = (dir.path() / "models").string();
    t.cache_dir = (dir.path() / "cache").string();
    fs::create_directories(t.root);

    // Default port 8662 busy -> auto-selects 8663
    in::set_port_probe([](int p) { return p == 8662 ? in::PortState::Busy : in::PortState::Free; });
    in::Options o;
    o.backend = "cpu";
    in::Start st;
    in::FlowError err;
    EXPECT(in::make_start(o, t, false, st, err) && st.settings.port == 8663);

    // Own server already listening on 8662 -> keeps 8662
    in::set_port_probe([](int p) { return p == 8662 ? in::PortState::Ours : in::PortState::Free; });
    EXPECT(in::make_start(o, t, false, st, err) && st.settings.port == 8662);

    // Explicit --port is preserved even when busy
    in::set_port_probe([](int) { return in::PortState::Busy; });
    o.port = "8662";
    EXPECT(in::make_start(o, t, false, st, err) && st.settings.port == 8662);

    // Existing config port is preserved even when busy
    o.port.clear();
    const fs::path conf = dir.path() / "tona.conf";
    std::ofstream(conf) << "TONA_PORT=8664\n";
    o.conf = conf.string();
    EXPECT(in::make_start(o, t, false, st, err) && st.had_conf && st.settings.port == 8664);

    in::set_port_probe({});
}

}  // namespace

int main() {
    return tona::test::guard("unit", [&] {
        return run("unit", [&] {
            test_unit_quote_strips_control_newlines();
            test_make_start_port_autoselect();
        });
    });
}
