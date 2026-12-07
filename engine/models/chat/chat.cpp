// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/chat/chat.h"

#include <algorithm>
#include <format>
#include <string>
#include <vector>

namespace tona::server {

namespace {

void dump_string(const std::string& s, std::string& out) {
    out += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            default:
                if (c < 0x20)
                    out += std::format("\\u{:04x}", c);
                else
                    out += (char)c;
        }
    }
    out += '"';
}

struct Style {
    const char* item;
    const char* key;
    bool sort;
};

void dump(const json& j, std::string& out, const Style& st);

void dump_object(const json& j, std::string& out, const Style& st) {
    std::vector<const std::string*> keys;
    for (auto it = j.begin(); it != j.end(); ++it) keys.push_back(&it.key());
    // Python sorts str keys by code point, which is the byte order of UTF-8
    if (st.sort) std::sort(keys.begin(), keys.end(), [](const auto* a, const auto* b) { return *a < *b; });
    out += '{';
    bool first = true;
    for (const std::string* k : keys) {
        if (!first) out += st.item;
        first = false;
        dump_string(*k, out);
        out += st.key;
        dump(j.at(*k), out, st);
    }
    out += '}';
}

void dump_array(const json& j, std::string& out, const Style& st) {
    out += '[';
    for (size_t i = 0; i < j.size(); i++) {
        if (i) out += st.item;
        dump(j[i], out, st);
    }
    out += ']';
}

void dump(const json& j, std::string& out, const Style& st) {
    switch (j.type()) {
        case json::value_t::object:
            dump_object(j, out, st);
            break;
        case json::value_t::array:
            dump_array(j, out, st);
            break;
        case json::value_t::string:
            dump_string(j.get<std::string>(), out);
            break;
        case json::value_t::boolean:
            out += j.get<bool>() ? "true" : "false";
            break;
        case json::value_t::null:
            out += "null";
            break;
        case json::value_t::number_float: {
            // Like Python repr(float): shortest form, whole numbers with ".0"
            std::string s = j.dump();
            if (s.find_first_of(".eE") == std::string::npos) s += ".0";
            out += s;
            break;
        }
        default:
            out += j.dump();
    }
}

}  // namespace

std::string to_pyjson(const json& j) {
    std::string s;
    dump(j, s, {", ", ": ", false});
    return s;
}

std::string to_compact_json(const json& j, bool sort_keys) {
    std::string s;
    dump(j, s, {",", ":", sort_keys});
    return s;
}

}  // namespace tona::server
