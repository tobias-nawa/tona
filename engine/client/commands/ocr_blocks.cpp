// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/ocr_blocks.h"

#include <cctype>
#include <cstdint>
#include <vector>

namespace tona::client {

namespace {

struct Entity {
    std::string_view name;
    char to;
};

constexpr Entity kEntities[] = {{"&amp;", '&'},  {"&lt;", '<'},   {"&gt;", '>'},
                                {"&quot;", '"'}, {"&#39;", '\''}, {"&nbsp;", ' '}};

// The text of one tag name, lower case ("TD" and "/td" give "td" and "/td")
std::string tag_name(std::string_view tag) {
    size_t i = 0;
    std::string out;
    if (i < tag.size() && tag[i] == '/') out.push_back(tag[i++]);
    for (; i < tag.size() && std::isalnum(static_cast<unsigned char>(tag[i])); ++i)
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(tag[i]))));
    return out;
}

// Appends the entity at `at` (decoded) and returns the length it used, 0 when there is none
size_t take_entity(std::string_view html, size_t at, std::string& out) {
    for (const Entity& e : kEntities)
        if (html.substr(at, e.name.size()) == e.name) return out.push_back(e.to), e.name.size();
    return 0;
}

// The string under a key, empty when the key is missing or not a string
std::string string_at(const nlohmann::json& obj, const char* key) {
    const auto it = obj.find(key);
    return it != obj.end() && it->is_string() ? it->get<std::string>() : std::string();
}

bool is_furniture(const std::string& type) { return type == "header" || type == "footer" || type == "page_number"; }

}  // namespace

std::string table_html_to_text(std::string_view html) {
    std::string out;
    bool first_cell = true;
    for (size_t i = 0; i < html.size();) {
        if (html[i] == '<') {
            const size_t end = html.find('>', i);
            if (end == std::string_view::npos) break;
            const std::string name = tag_name(html.substr(i + 1, end - i - 1));
            if (name == "td" || name == "th") {
                if (!first_cell) out.push_back('\t');
                first_cell = false;
            } else if (name == "/tr") {
                out.push_back('\n');
                first_cell = true;
            }
            i = end + 1;
        } else if (const size_t used = html[i] == '&' ? take_entity(html, i, out) : 0; used > 0) {
            i += used;
        } else {
            out.push_back(html[i++]);
        }
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == '\t')) out.pop_back();
    return out;
}

std::string blocks_to_text(const nlohmann::json& blocks) {
    std::string out;
    if (!blocks.is_array()) return out;
    for (const nlohmann::json& b : blocks) {
        if (!b.is_object()) continue;
        const std::string type = string_at(b, "type");
        const std::string content = string_at(b, "content");
        if (content.empty() || is_furniture(type)) continue;
        const std::string text = type == "table" ? table_html_to_text(content) : content;
        if (text.empty()) continue;
        const auto merge = b.find("merge_prev");
        const bool joins = merge != b.end() && merge->is_boolean() && merge->get<bool>() && !out.empty();
        out += out.empty() ? "" : joins ? " " : "\n\n";
        out += text;
    }
    return out;
}

}  // namespace tona::client
