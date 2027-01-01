// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/memory/memory_nomem.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "context/session/private_file.h"
#include "third_party/nlohmann/json.hpp"

namespace tona::context {

namespace {

constexpr size_t kMaxSessions = 4000;

std::string hex(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(v));
    return buf;
}

}  // namespace

NoMemorySessions::NoMemorySessions(const std::filesystem::path& dir) {
    if (dir.empty()) return;
    file_ = dir / "no-memory-sessions.json";
    std::ifstream in(file_, std::ios::binary);
    if (!in) return;
    std::ostringstream ss;
    ss << in.rdbuf();
    const auto doc = nlohmann::json::parse(ss.str(), nullptr, false);
    if (!doc.is_object() || !doc.contains("sessions") || !doc["sessions"].is_array()) return;
    for (const auto& s : doc["sessions"]) {
        if (!s.is_string()) continue;
        const std::string text = s.get<std::string>();
        if (text.size() != 16) continue;
        char* end = nullptr;
        const uint64_t v = std::strtoull(text.c_str(), &end, 16);
        if (end != text.c_str() + 16 || !set_.insert(v).second) continue;
        order_.push_back(v);
    }
}

bool NoMemorySessions::contains(uint64_t session) const {
    const std::lock_guard<std::mutex> lock(mu_);
    return set_.contains(session);
}

void NoMemorySessions::add(uint64_t session, bool persist) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (!set_.insert(session).second) return;
    order_.push_back(session);
    while (order_.size() > kMaxSessions) {
        set_.erase(order_.front());
        order_.pop_front();
    }
    if (persist) save_locked();
}

void NoMemorySessions::save_locked() const {
    if (file_.empty() || !make_private_dir(file_.parent_path())) return;
    nlohmann::json list = nlohmann::json::array();
    for (const uint64_t s : order_) list.push_back(hex(s));
    (void)write_private_atomic(file_, nlohmann::json{{"sessions", list}}.dump());
}

}  // namespace tona::context
