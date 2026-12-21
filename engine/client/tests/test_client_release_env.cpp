// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The client against a release installation: doctor's VRAM check on unified memory, model-id validation of `tona
// models rm`, and the drafter after `tona use`. HOME is the test's own, so save_settings never reaches ~/.config/tona.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "client/commands/commands.h"
#include "client/foreground.h"
#include "client/tests/client_testkit.h"
#include "core/catalog.h"
#include "core/config.h"
#include "core/sys.h"

using namespace tona::client;
using namespace tona::test;

namespace {

void test_release_env() {
    // H2: macOS unified memory allows vram_limit_gb == vram_total_gb without failing doctor
    Facts mf;
    mf.ram_total_gb = 32.0, mf.ram_limit_gb = 26.0, mf.vram_total_gb = 24.9, mf.vram_limit_gb = 24.9;
    mf.unified_memory = true, mf.server_binary_exists = true, mf.model_present = true, mf.drafter_present = true;
    auto vram_ok = [](const Facts& f) {
        for (const Check& c : run_checks(f))
            if (c.name == "vram") return c.ok;
        return false;
    };
    EXPECT(vram_ok(mf));
    mf.unified_memory = false;
    EXPECT(!vram_ok(mf));

    // Sec M4: strict model-id validation rejects path separators, drive colons, leading dots, and traversal
    const TempDir dir("audit3a-rm");
    const ScopedHome home(dir.path());  // save_settings below writes $HOME/.config/tona/tona.conf
    Env env = Env::for_release(dir.path().string());
    EXPECT(env.conf.starts_with(dir.path().string()));
    auto ctrl = system_control(env);
    for (const char* bad : {"", "..", "../x", "a/b", R"(a\b)", "C:foo", ".hidden"})
        EXPECT(ctrl->remove(bad).starts_with("not a model id:"));

    // C2: prepare_switch updates s.drafter to the target model's default_drafter (not the old model's)
    const std::vector<tona::install::ModelInfo> cat = {
        {"coder-iq1_m", "", "model", "", "", "", 0, true, true},
        {"mtp-q8_0", "", "drafter", "", "", "", 0, true, true},
        {"inkling-2-mini-iq3_s", "", "model", "", "", "", 0, true, true},
        {"ministral-3-14b", "", "model", "", "", "", 0, true, true},
        {"ornith-1.5-35b-a3b", "", "model", "", "", "", 0, true, true},
        {"dspark-inkling-2-mini-q8_0", "", "drafter", "", "", "", 0, true, true},
    };
    tona::install::Settings s;
    s.backend = "hip", s.model = "inkling-2-mini-iq3_s", s.drafter = "dflash", s.ctx_auto = false;
    EXPECT(save_settings(env, s).empty());
    EXPECT(prepare_switch(env, cat, "ornith-1.5-35b-a3b").empty() && load_settings(env).drafter == "none");
    EXPECT(prepare_switch(env, cat, "ministral-3-14b").empty() && load_settings(env).drafter == "none");
    EXPECT(prepare_switch(env, cat, "coder-iq1_m").empty() && load_settings(env).drafter == "mtp");
}

// Only the document reader installed (speech unticked in setup): the server starts for /v1/ocr without a chat model
void test_documents_only_start() {
    const TempDir dir("documents-only");
    const ScopedHome home(dir.path());
    Env env = Env::for_release((dir.path() / "root").string());
    env.conf = (dir.path() / "tona.conf").string();
    env.state_dir = (dir.path() / "state").string();
    env.no_systemd = true;
    tona::install::Settings s;
    s.model = "mineru-2.5-pro";
    EXPECT(save_settings(env, s).empty());
    EXPECT(plan_foreground(env).error.contains("tona setup"));  // nothing installed yet
    const tona::install::CatalogEntry* ocr = tona::install::find_entry("mineru-2.5-pro");
    EXPECT(ocr != nullptr);
    const std::filesystem::path file = tona::install::model_dir(env.models_dir, *ocr) / ocr->files[0].name();
    std::filesystem::create_directories(file.parent_path());
    std::ofstream(file) << "x";
    const ForegroundPlan p = plan_foreground(env);
    EXPECT(p.error.empty());
    const auto& argv = p.launch.argv;
    EXPECT(std::ranges::find(argv, "--models-dir") != argv.end());
    EXPECT(std::ranges::find(argv, "--models-catalog") == argv.end());
}

}  // namespace

int main() {
    return run("client_release_env", [] {
        test_release_env();
        test_documents_only_start();
    });
}
