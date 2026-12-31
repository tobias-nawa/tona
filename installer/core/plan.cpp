// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/plan.h"

#include <algorithm>

#include "base/json_safe.h"
#include "core/catalog.h"
#include "core/sys.h"
#include "third_party/nlohmann/json.hpp"

namespace tona::install {

namespace {

using nlohmann::json;

std::string json_str(const json& obj, const char* key, const char* fallback = "") {
    const auto it = obj.find(key);
    return it != obj.end() && it->is_string() ? it->get<std::string>() : std::string(fallback);
}

double json_num(const json& obj, const char* key) {
    const auto it = obj.find(key);
    return it != obj.end() && it->is_number() ? it->get<double>() : 0.0;
}

bool json_bool(const json& obj, const char* key) {
    const auto it = obj.find(key);
    return it != obj.end() && it->is_boolean() && it->get<bool>();
}

}  // namespace

std::vector<std::string> models_of(const Settings& s) {
    std::vector<std::string> out;
    if (!s.model.empty()) out.push_back(s.model);
    for (const std::string& m : s.models)
        if (!m.empty() && m != s.model) out.push_back(m);
    return out;
}

bool documents_chosen(const Settings& s) {
    const std::vector<std::string> models = models_of(s);
    return std::ranges::any_of(models, [](const std::string& m) { return is_document_model(m); });
}

std::vector<ModelInfo> load_catalog(const std::string& repo) {
    // one source for catalog and checksums: toolchain/models.toml through tools/get_model.py
#ifdef _WIN32
    const std::optional<std::string> py = which("python");
#else
    const std::optional<std::string> py = which("python3");
#endif
    std::vector<ModelInfo> out;
    if (!py) return out;
    const RunResult r = run_process({*py, "-I", repo + "/tools/get_model.py", "--list"});
    if (r.status != 0) return out;
    const json j = tona::safe_json_parse(r.out);
    if (!j.is_array()) return out;
    for (const json& e : j) {
        if (!e.is_object()) continue;
        ModelInfo m;
        m.id = json_str(e, "id");
        m.title = json_str(e, "title");
        m.kind = json_str(e, "kind", "model");
        m.license = json_str(e, "license");
        m.quality = json_str(e, "quality");
        m.first_file = json_str(e, "first_file");
        m.size_gb = json_num(e, "size_gb");
        m.tested = json_bool(e, "tested");
        m.present = json_bool(e, "present");
        out.push_back(m);
    }
    return out;
}

}  // namespace tona::install
