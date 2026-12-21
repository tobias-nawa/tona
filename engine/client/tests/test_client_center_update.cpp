// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The update keys through the control centre: the state the frame after a key draws from already holds what the key
// did, with no round of the loop in between (#1393).
#include <string>

#include "client/tests/center_rig.h"
#include "update/tests/update_testkit.h"
#include "update/updater.h"

namespace {

bool has(const std::string& text, const std::string& part) { return text.contains(part); }

void test_the_c_key_shows_its_state_in_the_next_frame() {
    TempDir dir("center-c-key");
    EXPECT(!remote().url.empty());  // the rig's helper; the keys here belong to a local centre
    TestServer server;
    up::SwitchConfig sw;
    sw.restart = [](std::string&) { return true; };
    Center c(checkout_on(dir), local_opts(), std::make_unique<FakeControl>());
    CenterProbe::set_updater(c, std::make_unique<tona::update::Updater>(make_env(server, dir.path()), sw, true));
    UiState& ui = CenterProbe::ui(c);

    CenterProbe::apply(c, {ActionKind::UpdateKey, "c"});
    EXPECT(has(ui.message, "Press c again to turn update checks on"));
    CenterProbe::apply(c, {ActionKind::UpdateKey, "c"});
    EXPECT(ui.update.enabled && ui.update.checks_on);
    EXPECT(ui.update.message == "Update checks are on");  // what the next frame draws, with no tick in between

    CenterProbe::apply(c, {ActionKind::UpdateKey, "c"});
    CenterProbe::apply(c, {ActionKind::UpdateKey, "c"});
    EXPECT(!ui.update.checks_on);
}

}  // namespace

int main() {
    return run("client_center_update", [] { test_the_c_key_shows_its_state_in_the_next_frame(); });
}
