// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/history.h"

#include <filesystem>
#include <fstream>
#include <sstream>

#include "base/json_safe.h"
#include "third_party/nlohmann/json.hpp"

namespace fs = std::filesystem;

namespace tona::client {

using nlohmann::json;

namespace {

std::string history_path(const std::string& state_dir) { return state_dir + "/launches.json"; }

std::string json_str(const json& obj, const char* key) {
    const auto it = obj.find(key);
    return it != obj.end() && it->is_string() ? it->get<std::string>() : std::string();
}

int64_t json_i64(const json& obj, const char* key) {
    const auto it = obj.find(key);
    return it != obj.end() && it->is_number_integer() ? it->get<int64_t>() : 0;
}

}  // namespace

std::vector<LaunchEntry> load_launches(const std::string& state_dir) {
    std::vector<LaunchEntry> out;
    std::ifstream f(history_path(state_dir));
    if (!f) return out;
    std::ostringstream ss;
    ss << f.rdbuf();
    const json j = tona::safe_json_parse(ss.str());
    if (!j.is_array()) return out;
    for (const json& e : j) {
        if (!e.is_object()) continue;
        LaunchEntry l;
        l.agent = json_str(e, "agent");
        l.project = json_str(e, "project");
        l.model = json_str(e, "model");
        l.time = json_i64(e, "time");
        if (!l.agent.empty()) out.push_back(l);
        if (out.size() >= kMaxLaunches) break;
    }
    return out;
}

std::string record_launch(const std::string& state_dir, const LaunchEntry& entry) {
    std::vector<LaunchEntry> all = load_launches(state_dir);
    all.insert(all.begin(), entry);
    if (all.size() > kMaxLaunches) all.resize(kMaxLaunches);
    json j = json::array();
    for (const LaunchEntry& l : all)
        j.push_back({{"agent", l.agent}, {"project", l.project}, {"model", l.model}, {"time", l.time}});
    std::error_code ec;
    fs::create_directories(state_dir, ec);
    const std::string tmp = history_path(state_dir) + ".new";
    {
        std::ofstream f(tmp);
        if (!(f << j.dump(1))) return tmp + ": cannot write";
    }
    fs::rename(tmp, history_path(state_dir), ec);
    return ec ? history_path(state_dir) + ": " + ec.message() : "";
}

}  // namespace tona::client
