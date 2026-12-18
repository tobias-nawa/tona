// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/tests/walk/walk_world.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <utility>

#include "client/control.h"
#include "client/offer.h"
#include "core/catalog.h"
#include "testing/test_support.h"

namespace tona::walk {

using namespace tona::client;

Action press(UiState& s, std::string_view bytes) {
    Action last;
    for (const Key& k : parse_keys(std::string(bytes))) {
        const Action a = handle_key(s, k);
        if (a.kind != ActionKind::None) last = a;
    }
    return last;
}

namespace {

std::string read_all(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

const install::ModelInfo* info_of(const std::vector<install::ModelInfo>& cat, const std::string& id) {
    for (const install::ModelInfo& m : cat)
        if (m.id == id) return &m;
    return nullptr;
}

}  // namespace

World::World(std::string dir) : data_dir(std::move(dir)) {
    seed.offer = build_offer(nullptr);
    seed.catalog = install::release_catalog((std::filesystem::temp_directory_path() / "tona-walk-none").string());
    // The models on the disk: the offer's picks, in the order of the cards (offered ones only)
    std::vector<std::string> ids;
    for (const ModelCard& c : seed.offer.cards)
        if (!c.coming && !c.id.empty() && info_of(seed.catalog, c.id)) ids.push_back(c.id);
    loaded_id = !ids.empty() ? ids[0] : "", other_id = ids.size() > 1 ? ids[1] : "",
    download_id = ids.size() > 2 ? ids[2] : "";
    for (install::ModelInfo& m : seed.catalog) {
        internal_ids.push_back(m.id);
        m.present = m.id == loaded_id || m.id == other_id;
        m.tested = true;
    }
    if (const install::ModelInfo* m = info_of(seed.catalog, loaded_id)) file_of_loaded = m->first_file;
    seed.ram_total_gb = 64, seed.vram_total_gb = 16;
    seed.now = 1763925000;
    seed.rates = {0, 114, 116, 116, 118, 116, 116, 117, 115, 116};
    seed.projects = {"api-core", "shop"};
    seed.agents.project = "~/projects/sensor-daemon";
    seed.agents.agent = 0;  // the first agent on PATH decides in the program: fixed here
    seed.languages = {{"Rust", 0.81}, {"Shell", 0.12}};
    seed.launches = {{"pi", "~/api-core", "Ornith", 1763924000}};
    seed.config = Config{};
    seed.config.s.ram_gb = 48, seed.config.s.vram_gb = 14;  // what the setup writes; 0 is an old or empty config
    seed.api_key = "abcd11112222wxyz";
}

nlohmann::json World::status(const std::string& file) const {
    nlohmann::json d = nlohmann::json::parse(read_all(data_dir + "/" + file));
    if (d.contains("config") && !file_of_loaded.empty()) d["config"]["model"] = file_of_loaded;
    return d;
}

UiState World::running(const std::string& status_file) const {
    UiState s = seed;
    s.server = parse_status(status(status_file), true, "");
    s.loaded_id = model_id_of_file(s.catalog, s.server.model_file);
    return s;
}

UiState World::empty() const {
    UiState s = seed;
    for (install::ModelInfo& m : s.catalog) m.present = false;
    s.server = parse_status({}, false, "");
    return s;
}

UiState World::down(const std::string& why) const {
    UiState s = seed;
    s.server = parse_status({}, false, why);
    s.checks = {{"binaries", true, "tona-server found", ""},
                {"port", false, "8662 is not answering", "run: tona start"}};
    return s;
}

void give_policy(UiState& s, const std::string& model_id) {
    for (ModelCard& c : s.offer.cards)
        if (c.id == model_id)
            c.policy_name = "Acceptable Use Policy", c.policy_url = "https://example.com/policy",
            c.policy_accepted = false;
}

}  // namespace tona::walk
