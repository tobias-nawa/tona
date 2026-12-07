// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "update/state.h"

#include <fstream>
#include <sstream>

#include "third_party/nlohmann/json.hpp"
#include "update/crypto.h"
#include "update/fsutil.h"
#include "update/manifest.h"

namespace tona::update {

namespace {

constexpr size_t kMaxStateBytes = 4096;

StateResult bad(const std::string& why) {
    StateResult r;
    r.error = "state.json: " + why + " (fix or delete it)";
    return r;
}

}  // namespace

StateResult load_state(const Layout& layout) {
    StateResult r;
    std::ifstream in(layout.state(), std::ios::binary);
    if (!in) {
        r.ok = true;  // first run
        return r;
    }
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    if (text.size() > kMaxStateBytes) return bad("too large");
    const auto j = nlohmann::json::parse(text, nullptr, false);
    const size_t expected_keys = j.is_object() && j.contains("platform") ? 3 : 2;
    if (!j.is_object() || !j.contains("seq") || !j.contains("checks") || j.size() != expected_keys ||
        !j["seq"].is_number_unsigned() || !j["checks"].is_boolean())
        return bad("unexpected content");
    if (j.contains("platform")) {
        if (!j["platform"].is_string()) return bad("unexpected content");
        const std::string plat = j["platform"].get<std::string>();
        if (!plat.empty() && !is_known_platform(plat)) return bad("unexpected platform");
        r.state.platform = plat;
    }
    r.state.seq = j["seq"].get<uint64_t>();
    r.state.checks_enabled = j["checks"].get<bool>();
    r.ok = true;
    return r;
}

std::string save_state(const Layout& layout, const State& state) {
    try {
        nlohmann::json j = {{"seq", state.seq}, {"checks", state.checks_enabled}};
        if (!state.platform.empty()) j["platform"] = state.platform;
        const Dir root = Dir::open(layout.root.string());
        uint8_t rnd[6];
        random_bytes(rnd, sizeof rnd);
        const std::string tmp = "state.json.tmp-" + to_hex(rnd, sizeof rnd);
        {
            FileWriter w(root, tmp);
            const std::string body = j.dump() + "\n";
            if (!w.write(body.data(), body.size())) throw FsError("cannot write state.json");
            w.finish(0600);
        }
        if (!root.rename_child(tmp, "state.json")) {
            root.unlink_child(tmp);
            throw FsError("cannot replace state.json");
        }
        fsync_dir(root);
        return "";
    } catch (const std::exception& e) {
        return e.what();
    }
}

}  // namespace tona::update
