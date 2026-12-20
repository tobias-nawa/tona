// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/views/server_view.h"

#include <algorithm>
#include <cmath>

#include "client/views/term.h"
#include "core/room.h"

namespace tona::client {

double Memory::ram_nominal_gb() const {
    return ram_total > 0 ? install::nominal_ram_gb(static_cast<uint64_t>(ram_total)) : 0;
}

double Memory::vram_nominal_gb() const {
    return vram_total > 0 ? install::nominal_vram_gb(static_cast<uint64_t>(vram_total)) : 0;
}

namespace {

using top::jnum;
using top::jstr;
using top::sanitize_terminal_text;

std::string jclean(const json& j, const char* key, const std::string& fallback = "") {
    return sanitize_terminal_text(jstr(j, key, fallback));
}

bool jbool(const json& j, const char* key) {
    return j.is_object() && j.contains(key) && j[key].is_boolean() && j[key].get<bool>();
}

int64_t safe_i64(double v) {
    constexpr double kLo = -9e18, kHi = 9e18;
    if (!std::isfinite(v) || v < kLo || v > kHi) return -1;
    return static_cast<int64_t>(v);
}

Conversation parse_conversation(const json& a, const std::string& state) {
    Conversation c;
    const json origin = a.is_object() && a.contains("origin") ? a["origin"] : json::object();
    c.agent = jclean(origin, "agent"), c.project = jclean(origin, "project"), c.role = jclean(origin, "role");
    c.state = state;
    c.tok_s = jnum(a, "tok_s");
    const double done = jnum(a, "prefill_done"), total = jnum(a, "prefill_total"), elapsed = jnum(a, "elapsed");
    c.prefill_fraction = total > 0 ? std::min(1.0, done / total) : 0;
    c.prefill_tok_s = elapsed > 0 ? done / elapsed : 0;
    return c;
}

void parse_requests(const json& engine, ServerView& v) {
    // engine.active lists every running request; an older server only has the engine itself
    std::vector<json> active;
    if (engine.contains("active") && engine["active"].is_array())
        active.assign(engine["active"].begin(), engine["active"].end());
    else if (jstr(engine, "state", "idle") != "idle")
        active.push_back(engine);
    for (const json& a : active) {
        const std::string state = jstr(a, "state");
        if (state == "decode" || state == "prefill" || state == "parked")
            v.running.push_back(parse_conversation(a, state));
    }
    v.queue = (int)jnum(engine, "queue");
    v.slots = (int)jnum(engine, "slots");
    if (engine.contains("waiting") && engine["waiting"].is_array())
        for (const json& w : engine["waiting"]) {
            Conversation c;
            c.agent = jclean(w, "agent"), c.project = jclean(w, "project"), c.role = jclean(w, "role"),
            c.state = "waiting";
            v.running.push_back(c);
        }
}

void parse_memory(const json& status, ServerView& v) {
    const json sys = status.contains("system") && status["system"].is_object() ? status["system"] : json::object();
    const json gpu = sys.contains("gpu") && sys["gpu"].is_object() ? sys["gpu"] : json::object();
    const json ram = sys.contains("ram") && sys["ram"].is_object() ? sys["ram"] : json::object();
    v.mem.vram_used = jnum(gpu, "vram_used"), v.mem.vram_total = jnum(gpu, "vram_total");
    v.mem.unified = jbool(gpu, "unified");
    v.mem.ram_total = jnum(ram, "total"), v.mem.ram_available = jnum(ram, "available");
    const json cfg = status.contains("config") && status["config"].is_object() ? status["config"] : json::object();
    // Pinned experts, plus the KV cache when it lives in RAM (apps/tona_server.cpp: config.kv_in)
    double tona = jnum(cfg, "pinned_gb");
    if (jstr(cfg, "kv_in") == "RAM") tona += jnum(cfg, "kv_gb");
    v.mem.ram_tona = tona * 1e9;
    v.mem.tona_gpu = jnum(cfg, "vram_gb") * 1e9;
}

void parse_phases(const json& status, ServerView& v) {
    if (!status.contains("phases") || !status["phases"].is_array()) return;
    for (const json& p : status["phases"]) {
        if (!p.is_object()) continue;
        LoadPhase ph;
        ph.name = jclean(p, "name");
        ph.done = p.contains("t1") && !p["t1"].is_null();
        const double total = jnum(p, "total");
        ph.fraction = ph.done ? 1.0 : total > 0 ? std::min(1.0, jnum(p, "done") / total) : 0;
        v.phases.push_back(ph);
    }
}

void parse_kv_pool(const json& status, ServerView& v) {
    if (status.contains("kv_pool") && status["kv_pool"].is_object()) {
        const json& kp = status["kv_pool"];
        v.kv_pool.present = true;
        v.kv_pool.vram_kv_mb = jnum(kp, "vram_kv_mb");
        v.kv_pool.gtt_kv_mb = jnum(kp, "gtt_kv_mb");
        v.kv_pool.headroom_mb = jnum(kp, "headroom_mb");
        v.kv_pool.slots_active = (int)jnum(kp, "slots_active");
        v.kv_pool.slots_cold = (int)jnum(kp, "slots_cold");
        v.kv_pool.slots_parked = (int)jnum(kp, "slots_parked");
        v.kv_pool.priority = jclean(kp, "priority");
    }
    if (status.contains("vram_reserve") && status["vram_reserve"].is_object()) {
        const json& vr = status["vram_reserve"];
        v.kv_pool.reserve_floor_bytes = jnum(vr, "floor_bytes");
        v.kv_pool.observed_other_vram_bytes = jnum(vr, "observed_other_bytes");
        v.kv_pool.effective_reserve_bytes = jnum(vr, "effective_reserve_bytes");
        v.kv_pool.reserve_adaptive = jbool(vr, "adaptive");
    }
}

}  // namespace

double ServerView::load_fraction() const {
    if (ready) return 1;
    if (unloaded || phases.empty()) return 0;
    double sum = 0;
    for (const LoadPhase& p : phases) sum += p.fraction;
    return sum / (double)phases.size();
}

int ServerView::conversation_count() const {
    return (int)std::count_if(running.begin(), running.end(),
                              [](const Conversation& c) { return c.state != "waiting"; });
}

double ServerView::total_tok_s() const {
    double sum = 0;
    for (const Conversation& c : running)
        if (c.state == "decode") sum += c.tok_s;
    return sum;
}

std::string model_stem(const std::string& file) {
    std::string m = file;
    if (const size_t k = m.find("-00001-of-"); k != std::string::npos) m.resize(k);
    if (m.ends_with(".gguf")) m.resize(m.size() - 5);
    return m;
}

ServerView parse_status(const json& status, bool up, const std::string& error) {
    ServerView v;
    v.up = up, v.error = sanitize_terminal_text(error);
    if (!up || !status.is_object()) return v;
    v.ready = jbool(status, "ready");
    v.state = jclean(status, "state");
    v.unloaded = !v.ready && v.state == "unloaded";
    v.uptime = jnum(status, "uptime");
    if (status.contains("error")) v.error = jclean(status, "error");
    const json cfg = status.contains("config") && status["config"].is_object() ? status["config"] : json::object();
    v.model_file = jclean(cfg, "model"), v.drafter = jclean(cfg, "drafter"), v.n_ctx = jnum(cfg, "n_ctx");
    parse_phases(status, v);
    parse_memory(status, v);
    parse_kv_pool(status, v);
    if (status.contains("engine") && status["engine"].is_object()) parse_requests(status["engine"], v);
    if (status.contains("recent") && status["recent"].is_array())
        for (const json& r : status["recent"]) {
            RecentRequest x;
            x.time = safe_i64(jnum(r, "time")), x.agent = jclean(r, "agent"), x.project = jclean(r, "project");
            x.out_tokens = jnum(r, "out"), x.tok_s = jnum(r, "tok_s");
            v.recent.push_back(x);
        }
    return v;
}

}  // namespace tona::client
