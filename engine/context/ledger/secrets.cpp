// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/ledger/secrets.h"

#include <array>
#include <cctype>
#include <string>
#include <vector>

namespace tona::context {

namespace {

// Prefixes of tokens that vendors issue (GitHub, Stripe style, AWS, Slack, Google, JWT, OpenAI style)
constexpr std::array<std::string_view, 14> kPrefixes = {"sk-",  "sk_",  "pk_live",     "ghp_",  "gho_",
                                                        "ghs_", "ghu_", "github_pat_", "xoxb-", "xoxp-",
                                                        "AKIA", "ASIA", "AIza",        "eyJ"};

// Words of a name: split at separators and at a lower-to-upper step, lower-cased.
std::vector<std::string> words_of(std::string_view name) {
    std::vector<std::string> out;
    std::string cur;
    char prev = 0;
    for (const char c : name) {
        const bool alnum = std::isalnum(static_cast<unsigned char>(c)) != 0;
        const bool step =
            std::islower(static_cast<unsigned char>(prev)) != 0 && std::isupper(static_cast<unsigned char>(c)) != 0;
        if ((!alnum || step) && !cur.empty()) {
            out.push_back(cur);
            cur.clear();
        }
        if (alnum) cur.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        prev = c;
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

bool is_token_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_' || c == '-' || c == '+' || c == '/';
}

bool has_prefix(std::string_view v) {
    for (const auto p : kPrefixes) {
        if (v.starts_with(p) && v.size() >= p.size() + 6) return true;
    }
    return v.starts_with("-----BEGIN");
}

}  // namespace

bool secret_name(std::string_view name) {
    static constexpr std::array<std::string_view, 11> kWords = {
        "key", "token", "secret", "password", "passwd", "pwd", "credential", "credentials", "auth", "apikey", "bearer"};
    for (const auto& w : words_of(name)) {
        for (const auto k : kWords) {
            if (w == k) return true;
        }
    }
    return false;
}

bool secret_value(std::string_view value) {
    if (has_prefix(value)) return true;
    if (value.size() < 24 || value.contains('/') || value.contains('.')) return false;
    size_t digits = 0, letters = 0;
    for (const char c : value) {
        if (!is_token_char(c)) return false;
        digits += std::isdigit(static_cast<unsigned char>(c)) != 0;
        letters += std::isalpha(static_cast<unsigned char>(c)) != 0;
    }
    // Identifiers read as words with separators; a key is one run of letters and digits
    return digits >= 4 && letters >= 8 && !value.contains('_');
}

namespace {

size_t skip_blanks(std::string_view t, size_t i, bool quotes) {
    while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || (quotes && (t[i] == '"' || t[i] == '\'')))) i++;
    return i;
}

// "name = value" or "name: value" where the name says secret: an assignment takes any value of 4 characters, a colon
// only a value that mixes in digits (so that "token: bucket algorithm" stays prose).
bool assigned_secret(std::string_view text, size_t name_end, std::string_view name) {
    const size_t k = skip_blanks(text, name_end, false);
    if (k >= text.size() || (text[k] != '=' && text[k] != ':')) return false;
    if (k + 1 < text.size() && text[k + 1] == '=') return false;
    if (!secret_name(name)) return false;
    const size_t v = skip_blanks(text, k + 1, true);
    size_t e = v;
    while (e < text.size() && is_token_char(text[e])) e++;
    const std::string_view val = text.substr(v, e - v);
    const bool mixed = val.find_first_of("0123456789") != std::string_view::npos;
    return val.size() >= 4 && (text[k] == '=' || (mixed && val.size() >= 6));
}

}  // namespace

bool contains_secret(std::string_view text) {
    size_t i = 0;
    while (i < text.size()) {
        if (!is_token_char(text[i])) {
            i++;
            continue;
        }
        size_t j = i;
        while (j < text.size() && is_token_char(text[j])) j++;
        const std::string_view tok = text.substr(i, j - i);
        if (secret_value(tok) || assigned_secret(text, j, tok)) return true;
        i = j;
    }
    return false;
}

}  // namespace tona::context
