// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/control.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <filesystem>
#include <format>
#include <sstream>

#include "base/env.h"
#include "base/io/httplib_include.h"
#include "base/json_safe.h"
#include "client/background.h"
#include "client/reach_http.h"
#include "client/settings.h"
#include "client/views/term.h"
#include "core/catalog.h"
#include "core/config.h"
#include "core/flow.h"
#include "core/policy/use_policy.h"
#include "core/release/model_fetch.h"
#include "core/space.h"
#include "core/sys.h"
#include "third_party/nlohmann/json.hpp"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

std::string last_line(const std::string& text) {
    std::string t = install::trim(text);
    const size_t nl = t.rfind('\n');
    return top::sanitize_terminal_text(nl == std::string::npos ? t : t.substr(nl + 1));
}

// Free bytes where the models go: the folder itself, else its nearest existing parent (it is created by the download)
uint64_t free_under(const std::string& dir) {
    std::error_code ec;
    fs::path p = fs::absolute(dir, ec);
    while (!p.empty() && !fs::exists(p, ec) && p.has_parent_path() && p != p.parent_path()) p = p.parent_path();
    const fs::space_info sp = fs::space(p, ec);
    return ec ? UINT64_MAX : sp.available;  // unknown: the check inside fetch_model still runs
}

bool is_model_id_char(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
}

bool valid_model_id(std::string_view id) {
    if (id.empty() || id.size() > 80 || id.contains("..")) return false;
    const auto first = static_cast<unsigned char>(id[0]);
    if (!((first >= 'a' && first <= 'z') || (first >= '0' && first <= '9'))) return false;
    return std::all_of(id.begin(), id.end(), [](char c) { return is_model_id_char(static_cast<unsigned char>(c)); });
}

#ifdef _WIN32
constexpr bool kHostWindows = true;
#else
constexpr bool kHostWindows = false;
#endif

class SystemControl : public Control {
public:
    explicit SystemControl(Env env) : env_(std::move(env)) {}

    std::string start() override {
        if (const std::string err = policy_gate(); !err.empty()) return err;
        if (const std::string err = env_.refresh_unit(); !err.empty()) return err;
        const Env env = current_env();
        if (env.release && env.windows && !tona::env::text("TONA_START_CMD")) {
            std::ostringstream bg;
            return start_background(env, bg) == 0 ? "" : "start failed: " + last_line(bg.str());
        }
        if (!env.release && !tona::env::text("TONA_START_CMD")) return run_checked(env.just_argv("start"), "start");
        return shell(env.start_command(), "start");
    }
    std::string stop() override {
        const Env env = current_env();
        if (env.release && env.windows) {
            std::ostringstream bg;
            return stop_background(env, bg) == 0 ? "" : "stop failed: " + last_line(bg.str());
        }
        if (!env.release) return run_checked(env.just_argv("stop"), "stop");
        return shell(env.stop_command(), "stop");
    }

    std::string restart() override {
        if (const std::string err = policy_gate(); !err.empty()) return err;
        if (const std::string err = env_.refresh_unit(); !err.empty()) return err;
        if (const std::string err = stop(); !err.empty()) return err;
        return start();
    }

    std::string download(const std::string& model_id, const std::string& drafter, const LineFn& line) override {
        const std::string mmproj = install::mmproj_entry_id(model_id);
        const std::array<std::string, 3> ids = {model_id, drafter, mmproj};
        if (!env_.release) {
            for (const std::string& id : ids) {
                if (const std::string err = download_policy_gate(id); !err.empty()) return err;
            }
        }
        // Together, before the first byte: model, drafter, and vision tower must fit at once
        uint64_t need = 0;
        for (const std::string& id : ids)
            if (!id.empty()) need += install::entry_split(id, env_.models_dir).download;
        if (const std::string err = space_error(
                model_id, need, env_.free_bytes ? env_.free_bytes(env_.models_dir) : free_under(env_.models_dir));
            !err.empty())
            return err;
        for (const std::string& id : ids) {
            if (id.empty()) continue;
            const std::string err = env_.release ? fetch_release(id, line) : fetch_checkout(id, line);
            if (!err.empty()) return err;
        }
        return {};
    }

    void cancel_downloads() override { install::download_stop() = true; }

    std::string remove(const std::string& model_id) override {
        if (!valid_model_id(model_id)) return "not a model id: " + model_id;
        std::error_code ec;
        const fs::path dir = fs::path(env_.models_dir) / model_id;
        if (!fs::is_directory(dir, ec)) return {};
        fs::remove_all(dir, ec);
        return ec ? dir.string() + ": " + ec.message() : "";
    }

private:
    Env current_env() const {
        Env env = env_;
        if (const int saved_port = load_settings(env_).port; saved_port > 0) env.port = saved_port;
        return env;
    }

    std::string download_policy_gate(const std::string& id) const {
        if (id.empty()) return {};
        const install::CatalogEntry* e = install::find_entry(id);
        return e ? install::policy_gate(*e, install::use_policy_of(*e), env_.models_dir, install::ModelSource{}) : "";
    }

    // The use policy of the model the server would load: accepted in its current form, from the stored record only
    // (no network on the way to a start; a check at the last download or accept stored what it saw)
    std::string policy_gate() const {
        const install::CatalogEntry* e = install::find_entry(load_settings(env_).model);
        return e ? install::start_gate(*e, install::use_policy_of(*e), env_.models_dir) : "";
    }

    std::string shell(const std::string& cmd, const char* what) const {
        const install::RunResult r = install::run(cmd);
        return r.status == 0 ? "" : std::format("{} failed ({}): {}", what, r.status, last_line(r.out));
    }

    std::string run_checked(const std::vector<std::string>& argv, const char* what) const {
        const install::RunResult r = install::run_process(argv);
        return r.status == 0 ? "" : std::format("{} failed ({}): {}", what, r.status, last_line(r.out));
    }

    std::string fetch_release(const std::string& id, const LineFn& line) const {
        const install::CatalogEntry* e = install::find_entry(id);
        if (!e) return "unknown model: " + id;
        install::ModelSource src;
        return install::fetch_model(*e, env_.models_dir, src, "", line);
    }

    std::string fetch_checkout(const std::string& id, const LineFn& line) const {
        // tools/get_model.py resolves REPO from __file__, so it needs no working-directory change or shell
        const install::RunResult r = install::run_process(checkout_fetch_argv(env_.repo, id, kHostWindows), line);
        return r.status == 0 ? "" : "download of " + id + " failed: " + last_line(r.out);
    }

    Env env_;
};

const install::ModelInfo* find_model(const std::vector<install::ModelInfo>& catalog, const std::string& id) {
    for (const install::ModelInfo& m : catalog)
        if (m.id == id) return &m;
    return nullptr;
}

std::string extract_switch_error(const std::string& body, int status) {
    const nlohmann::json j = tona::safe_json_parse(body);
    if (j.is_object() && j.contains("error")) {
        if (j["error"].is_string()) return top::sanitize_terminal_text(j["error"].get<std::string>());
        if (j["error"].is_object()) {
            if (j["error"].contains("message") && j["error"]["message"].is_string())
                return top::sanitize_terminal_text(j["error"]["message"].get<std::string>());
            if (j["error"].contains("code") && j["error"]["code"].is_string())
                return top::sanitize_terminal_text(j["error"]["code"].get<std::string>());
        }
    }
    return "server answered " + std::to_string(status);
}

}  // namespace

LiveSwitchResult live_switch_model(const Env& env, const std::string& model_id) {
    httplib::Client cli("http://127.0.0.1:" + std::to_string(env.port));
    fast_refusal(cli);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(180, 0);
    httplib::Headers headers;
    if (const std::string key = load_local_api_key(env); !key.empty())
        headers.emplace("Authorization", "Bearer " + key);
    const std::string payload = nlohmann::json({{"model", model_id}}).dump();
    const auto res = cli.Post("/admin/switch", headers, payload, "application/json");
    // An accepted connection or full accept queue with no answer is a busy server: a restart would cut its work
    if (!res && reach_of(res, env.port) == Reach::Silent)
        return {LiveSwitchStatus::Failed, "the server accepts connections but did not answer in 180 s: it is busy"};
    if (!res) return {LiveSwitchStatus::Unsupported, {}};
    if (res->status == 200) return {LiveSwitchStatus::Switched, {}};
    if (res->status == 404 || res->status == 405 || res->status == 501) return {LiveSwitchStatus::Unsupported, {}};
    return {LiveSwitchStatus::Failed, extract_switch_error(res->body, res->status)};
}

std::string space_error(const std::string& what, uint64_t need, uint64_t free_bytes) {
    if (need == 0 || free_bytes >= need + install::kBufferBytes) return {};
    return std::format("not enough free space for {}: {} needed, {} free, and {} must stay free", what,
                       install::size_text(static_cast<double>(need)),
                       install::size_text(static_cast<double>(free_bytes)),
                       install::size_text(static_cast<double>(install::kBufferBytes)));
}

std::unique_ptr<Control> system_control(const Env& env) { return std::make_unique<SystemControl>(env); }

std::vector<std::string> checkout_fetch_argv(const std::string& repo, const std::string& id, bool windows) {
    return {windows ? "python" : "python3", "-I", repo + "/tools/get_model.py", id};
}

std::vector<install::ModelInfo> installed_catalog(const Env& env) { return install::catalog_of(env.target()); }

std::string model_id_of_file(const std::vector<install::ModelInfo>& catalog, const std::string& file) {
    for (const install::ModelInfo& m : catalog)
        if (m.kind == "model" && !file.empty() && m.first_file == file) return m.id;
    return {};
}

std::string plan_switch_settings(const Env& env, const std::vector<install::ModelInfo>& catalog,
                                 const std::string& model_id, install::Settings& out) {
    if (install::is_audio_model(model_id))
        return model_id + " is an audio model; audio models are used via tona transcribe, not tona use";
    if (install::is_document_model(model_id))
        return model_id + " is a document model; the document reader is used via tona ocr, not tona use";
    const install::ModelInfo* m = find_model(catalog, model_id);
    if (!m || m->kind != "model") return "unknown model: " + model_id;
    install::Settings s = load_settings(env);
    const std::string drafter_kind = install::default_drafter(model_id, s);
    const std::string drafter = install::drafter_entry_id(drafter_kind, model_id);
    if (!m->present) return model_id + " is not installed (verified) yet: download it first";
    if (const install::CatalogEntry* e = install::find_entry(model_id)) {
        if (const std::string err = install::policy_start_gate(*e, install::use_policy_of(*e), env.models_dir);
            !err.empty())
            return err;
    }
    if (!drafter.empty()) {
        const install::ModelInfo* d = find_model(catalog, drafter);
        if (!d || !d->present)
            return "the drafter " + drafter + " of " + model_id + " is not installed: download it first";
    }
    s.model = model_id;
    s.drafter = drafter_kind;
    // "auto" is planned per model (its own pinning limit): the context of the old model does not carry over
    if (s.ctx_auto) local_resolver(env)(s);
    out = std::move(s);
    return {};
}

std::string prepare_switch(const Env& env, const std::vector<install::ModelInfo>& catalog,
                           const std::string& model_id) {
    install::Settings s;
    if (const std::string err = plan_switch_settings(env, catalog, model_id, s); !err.empty()) return err;
    return save_settings(env, s);
}

std::string switch_model(const Env& env, Control& control, const std::vector<install::ModelInfo>& catalog,
                         const std::string& model_id) {
    if (const std::string err = prepare_switch(env, catalog, model_id); !err.empty()) return err;
    return control.restart();
}

}  // namespace tona::client
