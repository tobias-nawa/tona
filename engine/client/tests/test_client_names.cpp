// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One name for a model and one set of figures in the commands without a screen (#1495): `tona status`, `models`,
// `config get model` and `use` name a model alike, resolve names like `tona setup --models`, and print memory as the
// size on the box.
#include "client/offer.h"
#include "client/tests/client_testkit.h"
#include "client/tests/commands_rig.h"
#include "core/catalog.h"
#include "core/config.h"
#include "core/flow.h"
#include "offer/offer.h"

using namespace tona::client;
using namespace tona::test;

namespace {

// #1495: a 16 GB card reports 16 GiB; every figure of the totals is the size on the box, as in `tona setup`
void test_status_memory_is_nominal() {
    Rig r("cmd-status-nominal");
    r.edit_status = [](nlohmann::json& j) {
        j["system"]["gpu"]["vram_total"] = 17163091968.0;  // what a 16 GB card reports
        j["system"]["ram"]["total"] = 33.5e9;              // a 32 GB kit: the system sees a little less
    };
    EXPECT(r.run({"status"}) == kExitOk);
    EXPECT(has(r.out.str(), "Graphics memory 14.2 of 16 GB") && !has(r.out.str(), "of 17 GB"));
    r.edit_status = [](nlohmann::json& j) {
        j["system"]["gpu"] = {{"vram_used", -1}, {"vram_total", -1}, {"unified", true}};
        j["system"]["ram"] = {{"total", 66.9e9}, {"available", 40e9}};  // 64 GB Mac
        j["config"]["vram_gb"] = 40;
    };
    EXPECT(r.run({"status"}) == kExitOk && has(r.out.str(), "Tona 40.0 of 64 GB"));
}

// #1495: status, api, models and config get name a model the same way: product name, id in parentheses
void test_one_model_name() {
    Rig r("cmd-model-name");
    EXPECT(r.run({"status"}) == kExitOk && has(r.out.str(), "Model: Ornith (ornith-1.5-35b-a3b)"));
    EXPECT(r.run({"models"}) == kExitOk && has(r.out.str(), "Coder (coder-iq1_m)\tinstalled"));
    // `config get model`: the id of the settings file, named like everywhere else; read-only
    EXPECT(tona::install::set_values(r.env.conf, {{"TONA_MODEL_ID", "coder-iq1_m"}}).empty());
    EXPECT(r.run({"config", "get", "model"}) == kExitOk && r.out.str() == "Coder (coder-iq1_m)\n");
    EXPECT(r.run({"config", "list"}) == kExitOk && !has(r.out.str(), "model="));
    EXPECT(r.run({"config", "set", "model", "ornith"}) == kExitUsage && has(r.err.str(), "tona use"));
    // An id the offer does not know stays as it is
    EXPECT(tona::install::set_values(r.env.conf, {{"TONA_MODEL_ID", "mystery-1"}}).empty());
    EXPECT(r.run({"config", "get", "model"}) == kExitOk && r.out.str() == "mystery-1\n");
}

// #1495: `tona use` takes the names `tona setup --models` takes: the id, the display name, an old short name, a prefix
void test_use_takes_setup_names() {
    Rig r("cmd-use-names");
    r.server_up = false;
    r.svc.status = [] { return parse_status({}, false, "refused"); };
    r.svc.offer = [] { return build_offer(nullptr); };
    r.svc.catalog = [&] { return tona::install::release_catalog(r.env.models_dir); };
    for (const tona::offer::ModelCard& c : tona::offer::model_cards()) {
        if (!c.listed || c.aliases.empty() || tona::install::is_audio_model(c.id)) continue;
        EXPECT(tona::install::resolve_model(c.aliases[0]) == c.id);
        // the same name reaches the same model: not "unknown", and not another model
        r.run({"use", c.aliases[0], "--no-restart"});
        EXPECT(!has(r.err.str(), "No model") && !has(r.err.str(), "unknown model"));
    }
    // the short form of a name: only a prefix of the id (as setup accepts it) reaches Inkling 2 Mini
    EXPECT(tona::install::resolve_model("inkling") == "inkling-2-mini-iq3_s");
    r.run({"use", "inkling", "--no-restart"});
    EXPECT(!has(r.err.str(), "No model"));
    EXPECT(r.run({"use", "no-such-model"}) == kExitUsage && has(r.err.str(), "No model 'no-such-model'"));
}

}  // namespace

int main(int argc, char** argv) {
    g_data = argc > 1 ? argv[1] : ".";
    return run("client_names", [] {
        test_status_memory_is_nominal();
        test_one_model_name();
        test_use_takes_setup_names();
    });
}
