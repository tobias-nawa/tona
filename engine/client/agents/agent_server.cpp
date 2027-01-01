// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/agents/agent_server.h"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <ostream>
#include <thread>

#include "base/io/httplib_include.h"
#include "base/json_safe.h"
#include "client/reach_http.h"
#include "client/views/term.h"
#include "core/sys.h"
#include "third_party/nlohmann/json.hpp"

namespace tona::client {

namespace {

using nlohmann::json;

std::string json_str(const json& obj, const char* key) {
    if (!obj.is_object()) return {};
    const auto it = obj.find(key);
    return it != obj.end() && it->is_string() ? it->get<std::string>() : std::string();
}

bool json_bool(const json& obj, const char* key) {
    if (!obj.is_object()) return false;
    const auto it = obj.find(key);
    return it != obj.end() && it->is_boolean() && it->get<bool>();
}

double json_num(const json& obj, const char* key) {
    if (!obj.is_object()) return 0.0;
    const auto it = obj.find(key);
    return it != obj.end() && it->is_number() ? it->get<double>() : 0.0;
}

int64_t json_i64(const json& obj, const char* key) {
    if (!obj.is_object()) return 0;
    const auto it = obj.find(key);
    return it != obj.end() && it->is_number_integer() ? it->get<int64_t>() : 0;
}

// True and the body for a 2xx answer
bool get(int port, const char* path, const httplib::Headers& headers, int timeout_s, std::string& body,
         Reach* reach = nullptr) {
    httplib::Client c("http://127.0.0.1:" + std::to_string(port));
    fast_refusal(c);
    c.set_connection_timeout(std::chrono::milliseconds(std::max(timeout_s * 1000, kConnectTimeoutMs)));
    c.set_read_timeout(timeout_s, 0);
    const auto res = c.Get(path, headers);
    if (reach) *reach = reach_of(res, port);
    if (!res || res->status < 200 || res->status > 299) return false;
    body = res->body;
    return true;
}

json get_json(int port, const char* path, const httplib::Headers& headers = {}, int timeout_s = 1) {
    std::string body;
    if (!get(port, path, headers, timeout_s, body)) return json();
    return tona::safe_json_parse(body);
}

std::string loading_line(const json& status) {
    std::string name = "\xe2\x80\xa6";  // …
    std::string percent;
    if (status.is_object() && status.contains("phases") && status["phases"].is_array() && !status["phases"].empty()) {
        const json& p = status["phases"].back();
        if (const std::string n = top::sanitize_terminal_text(json_str(p, "name")); !n.empty()) name = n;
        const double total = json_num(p, "total");
        if (total > 0) {
            const int pct = static_cast<int>(std::clamp(100.0 * json_num(p, "done") / total, 0.0, 100.0));
            percent = " " + std::to_string(pct) + "%";
        }
    }
    return "  loading: " + name + percent;
}

// The journal of the service says why it did not come up
void print_journal(std::ostream& err) {
    err << "\r\033[Ktona-server did not come up. Log:\n";
#ifndef _WIN32
    err << top::sanitize_terminal_lines(
        install::run("journalctl --user -u tona-server -n 15 -o cat --no-pager 2>&1").out);
#endif
}

const AgentModel* pick_active_model(const std::vector<AgentModel>& list) {
    for (const AgentModel& m : list)
        if (m.active) return &m;
    for (const AgentModel& m : list)
        if (m.loaded) return &m;
    return list.empty() ? nullptr : &list.front();
}

httplib::Headers auth_headers(const std::string& key) {
    return key.empty() ? httplib::Headers{} : httplib::Headers{{"Authorization", "Bearer " + key}};
}

std::string extract_load_error(int status, const std::string& body) {
    const json parsed = tona::safe_json_parse(body);
    // The reply carries text of the model file (GGUF metadata), so escape bytes must not reach the terminal
    if (const std::string msg = top::sanitize_terminal_text(json_str(parsed, "error")); !msg.empty()) return msg;
    if (parsed.is_object() && parsed.contains("error") && parsed["error"].is_object()) {
        if (const std::string msg = top::sanitize_terminal_text(json_str(parsed["error"], "message")); !msg.empty())
            return msg;
    }
    return "HTTP " + std::to_string(status);
}

bool service_failed() {
#ifdef _WIN32
    return false;
#else
    return install::run("systemctl --user -q is-failed tona-server 2>/dev/null").status == 0;
#endif
}

// Triggers POST /tona/v1/models/load asynchronously so wait_until_ready() can keep polling /status for progress.
struct LoadTrigger {
    std::mutex mu;
    bool requested = false;
    bool done = false;
    std::string error;
    std::thread worker;

    LoadTrigger() = default;
    LoadTrigger(const LoadTrigger&) = delete;
    LoadTrigger& operator=(const LoadTrigger&) = delete;
    LoadTrigger(LoadTrigger&&) = delete;
    LoadTrigger& operator=(LoadTrigger&&) = delete;

    ~LoadTrigger() {
        if (worker.joinable()) worker.join();
    }

    void start(int port, const httplib::Headers& headers, int timeout_s) {
        requested = true;
        worker = std::thread([this, port, headers, timeout_s] {
            httplib::Client c("http://127.0.0.1:" + std::to_string(port));
            fast_refusal(c);
            c.set_connection_timeout(2, 0);
            c.set_read_timeout(std::max(1, timeout_s), 0);
            const auto res = c.Post("/tona/v1/models/load", headers, "{}", "application/json");
            std::string fail;
            if (res && res->status != 409 && (res->status < 200 || res->status > 299))
                fail = extract_load_error(res->status, res->body);
            std::lock_guard<std::mutex> lk(mu);
            error = std::move(fail);
            done = true;
        });
    }

    std::string failure() {
        std::lock_guard<std::mutex> lk(mu);
        return done ? error : std::string();
    }
};

void wake_or_progress(const json& status, int port, const httplib::Headers& headers, int rem_s, LoadTrigger& load,
                      std::ostream& out) {
    if (json_str(status, "state") == "unloaded" && !load.requested) {
        load.start(port, headers, std::max(1, rem_s));
        out << "\r\033[K  loading: waking model\xe2\x80\xa6" << std::flush;
        return;
    }
    out << "\r\033[K" << loading_line(status) << std::flush;
}

}  // namespace

bool server_answers(int port, const std::string& key) {
    std::string body;
    return get(port, "/status", auth_headers(key), 1, body);
}

std::optional<bool> server_up_or_busy(int port, const std::string& key, std::ostream& out, std::ostream& err) {
    const Reach reach = server_reach(port, key);
    if (reach == Reach::Answered) return true;
    if (reach != Reach::Silent) return std::nullopt;
    // A second server beside one that only computes would fail on the port or double the memory
    if (wait_while_busy(port, key, kLauncherBusyWaitS, out)) return true;
    err << "tona: tona-server accepts connections but did not answer in " << kLauncherBusyWaitS
        << " s: it is busy or loading a model, not stopped. Try again in a moment (tona status).\n";
    return false;
}

Reach server_reach(int port, const std::string& key, int timeout_s) {
    std::string body;
    Reach reach = Reach::Failed;
    // A non-2xx answer (a key the server refuses) is still an answer: the server is there
    get(port, "/status", auth_headers(key), timeout_s, body, &reach);
    return reach;
}

bool wait_while_busy(int port, const std::string& key, int max_s, std::ostream& out) {
    const auto t0 = std::chrono::steady_clock::now();
    bool said = false;
    for (;;) {
        const Reach r = server_reach(port, key, said ? kBusyWindowS : 1);  // the line comes after the first second
        if (r == Reach::Answered) return true;
        if (r != Reach::Silent) return false;
        if (std::chrono::steady_clock::now() - t0 + std::chrono::seconds(kBusyWindowS) > std::chrono::seconds(max_s))
            return false;
        if (!said)
            out << "tona-server accepts connections but does not answer yet (busy or loading); waiting up to " << max_s
                << " s\n";
        said = true;
    }
}

std::string server_engine_state(int port, const std::string& key) {
    const json status = get_json(port, "/status", auth_headers(key));
    if (!status.is_object() || !status.contains("engine")) return {};
    return json_str(status["engine"], "state");
}

int64_t server_context_size(int port) {
    const json health = get_json(port, "/health", {}, 2);
    return json_i64(health, "n_ctx");
}

std::vector<AgentModel> server_models(int port, const std::string& key) {
    std::vector<AgentModel> out;
    const json models = get_json(port, "/v1/models", {{"Authorization", "Bearer " + key}}, 2);
    if (!models.is_object() || !models.contains("data") || !models["data"].is_array()) return out;
    for (const json& item : models["data"]) {
        const std::string id = json_str(item, "id");
        if (id.empty()) continue;
        AgentModel m;
        m.id = id;
        const std::string display = json_str(item, "display_name");
        m.name = !display.empty() ? display : id;
        if (item.contains("meta")) m.n_ctx = json_i64(item["meta"], "n_ctx");
        if (item.contains("vision")) m.vision = json_bool(item["vision"], "encoder");
        m.active = json_bool(item, "active");
        m.loaded = json_bool(item, "loaded");
        out.push_back(std::move(m));
    }
    return out;
}

void server_model_names(int port, const std::string& key, std::string& id, std::string& name) {
    const std::vector<AgentModel> list = server_models(port, key);
    if (const AgentModel* active = pick_active_model(list)) {
        id = active->id;
        name = active->name;
    }
}

bool server_reads_images(int port, const std::string& key) {
    const std::vector<AgentModel> list = server_models(port, key);
    const AgentModel* active = pick_active_model(list);
    return active != nullptr && active->vision;
}

bool wait_until_ready(int port, int wait_s, std::ostream& out, std::ostream& err, const std::string& key) {
    const httplib::Headers headers = auth_headers(key);
    const auto t0 = std::chrono::steady_clock::now();
    LoadTrigger load;
    for (;;) {
        std::string status_body;
        Reach reach = Reach::Failed;
        const json status = get(port, "/status", headers, kBusyWindowS, status_body, &reach)
                                ? tona::safe_json_parse(status_body)
                                : json();
        const auto waited = std::chrono::steady_clock::now() - t0;
        const bool timed_out = waited > std::chrono::seconds(wait_s);
        if (json_bool(status, "ready")) return out << "\r\033[K" << std::flush, true;
        if (const std::string fail = load.failure(); !fail.empty())
            return err << "\r\033[KError while loading: " << fail << "\n", false;
        if (!status.is_object()) {
            if (reach == Reach::Silent && timed_out)
                return err << "\r\033[Ktona-server accepts connections but did not answer within " << wait_s
                           << " s: it is busy or loading a model, try again later.\n",
                       false;
            if (service_failed() || timed_out) return print_journal(err), false;
        } else if (const std::string e = top::sanitize_terminal_text(json_str(status, "error")); !e.empty()) {
            return err << "\r\033[KError while loading: " << e << "\n", false;
        } else if (timed_out) {
            return err << "\r\033[Ktona-server did not become ready within " << wait_s << " s.\n", false;
        } else {
            const int elapsed_s = static_cast<int>(std::chrono::duration_cast<std::chrono::seconds>(waited).count());
            wake_or_progress(status, port, headers, wait_s - elapsed_s, load, out);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
}

}  // namespace tona::client
