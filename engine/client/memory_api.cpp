// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/memory_api.h"

#include "base/io/httplib_include.h"
#include "base/json_safe.h"
#include "client/reach_http.h"

namespace tona::client {

MemoryAnswer memory_call(int port, const std::string& api_key, const std::string& method, const std::string& path,
                         const nlohmann::json& body, int timeout_s) {
    httplib::Client c("http://127.0.0.1:" + std::to_string(port));
    fast_refusal(c);
    c.set_connection_timeout(timeout_s, 0);
    c.set_read_timeout(timeout_s, 0);
    httplib::Headers headers;
    if (!api_key.empty()) headers.emplace("Authorization", "Bearer " + api_key);
    const std::string payload = body.is_null() ? std::string{} : body.dump();
    const auto send = [&]() -> httplib::Result {
        if (method == "GET") return c.Get(path, headers);
        if (method == "DELETE") return c.Delete(path, headers);
        if (method == "PUT") return c.Put(path, headers, payload, "application/json");
        if (method == "PATCH") return c.Patch(path, headers, payload, "application/json");
        return c.Post(path, headers, payload, "application/json");
    };
    const httplib::Result res = send();
    MemoryAnswer out;
    if (!res) {
        out.silent = reach_of(res, port) == Reach::Silent;
        return out;
    }
    out.reached = true;
    out.status = res->status;
    out.body = tona::safe_json_parse(res->body);
    if (out.body.is_discarded()) out.body = nlohmann::json();
    return out;
}

std::string percent_encode(const std::string& text) {
    static const char* kHex = "0123456789ABCDEF";
    std::string out;
    for (const char ch : text) {
        const auto u = static_cast<unsigned char>(ch);
        if ((u >= '0' && u <= '9') || (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') || ch == '-' || ch == '.' ||
            ch == '_' || ch == '~' || ch == '/') {
            out.push_back(ch);
        } else {
            out.push_back('%');
            out.push_back(kHex[u >> 4]);
            out.push_back(kHex[u & 15]);
        }
    }
    return out;
}

std::string text_field(const nlohmann::json& j, const char* key) {
    if (!j.is_object()) return {};
    const auto it = j.find(key);
    return it != j.end() && it->is_string() ? it->get<std::string>() : std::string{};
}

bool flag_field(const nlohmann::json& j, const char* key) {
    if (!j.is_object()) return false;
    const auto it = j.find(key);
    return it != j.end() && it->is_boolean() && it->get<bool>();
}

nlohmann::json array_field(const nlohmann::json& j, const char* key) {
    if (!j.is_object()) return nlohmann::json::array();
    const auto it = j.find(key);
    return it != j.end() && it->is_array() ? *it : nlohmann::json::array();
}

}  // namespace tona::client
