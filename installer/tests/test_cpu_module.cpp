// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The cpu module of the installer (tona setup --backend cpu): see test_cpu_backend. Nothing here touches the real
// ~/.config: HOME and every directory are below a temporary folder.
#include <filesystem>
#include <string>

#include "core/module.h"
#include "core/release/release_steps.h"
#include "testing/test_support.h"

namespace fs = std::filesystem;
namespace in = tona::install;
using namespace tona::test;

namespace {

void test_hip_alias() {
    // "hip" alias resolves to the AMD HIP backend module alongside legacy "hip-gfx1200"
    const in::Module* hip_alias = in::find_module_named("hip");
    const in::Module* hip_legacy = in::find_module_named("hip-gfx1200");
    EXPECT(hip_alias != nullptr && hip_alias == hip_legacy && hip_alias->alias() == "hip");
}

// The cpu module: only by name, the hardware never picks it; its settings reach the unit and the conf; a build
// without the test model has an error before anything is downloaded; --no-service leaves out the unit
void test_cpu_backend(const fs::path& dir) {
    const in::Module* m = in::find_module_named("cpu");
    EXPECT(m && m->name() == "cpu");
    EXPECT(in::find_module_named("nope") == nullptr);
    const in::Hardware h;
    EXPECT(in::find_module(h) == nullptr);
    in::Settings s = m->recommend(h);
    EXPECT(s.backend == "cpu" && s.drafter == "none" && s.seqs == 1);
    bool warned = false;
    for (const in::Note& n : m->check(h, s)) warned = warned || n.warn;
    EXPECT(warned);  // the real catalog has no model for this backend
    const in::ServerLaunch l =
        in::server_launch(in::unit_spec(s, in::release_target("/home/u/.local/share/tona")), false);
    bool arg = false;
    for (size_t i = 0; i + 1 < l.argv.size(); i++) arg = arg || (l.argv[i] == "--backend" && l.argv[i + 1] == "cpu");
    EXPECT(arg);
    EXPECT(in::render_release_conf(s).contains("TONA_BACKEND=cpu\n"));
    EXPECT(!in::render_release_conf(in::Settings{}).contains("TONA_BACKEND"));
    s.unit = false;
    in::Target t = in::release_target((dir / "cpu-root").string());
    for (const in::Step& step : in::plan_release_steps(h, s, t, in::ReleaseSources{}))
        EXPECT(!step.title.contains("service") && !step.title.contains("autostart") && !step.title.contains("login"));
    s.unit = true;
    bool unit = false;
    for (const in::Step& step : in::plan_release_steps(h, s, t, in::ReleaseSources{}))
        unit = unit || step.title.contains("service") || step.title.contains("at every login");  // the Mac: an agent
    EXPECT(unit);
}

}  // namespace

int main() {
    return run("cpu_module", [] {
        TempDir dir("cpu_module");
        set_env("HOME", (dir.path() / "home").string().c_str());
        test_hip_alias();
        test_cpu_backend(dir.path());
    });
}
