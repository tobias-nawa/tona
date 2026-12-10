// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Single-pass first-byte dispatch index over special tokens for Tokenizer::encode.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tona::detail {

struct SpecialFrag {
    int32_t id;  // -1 = plain text
    size_t off;
    size_t len;
};

struct SpecialIndex {
    std::array<std::vector<int32_t>, 256> by_first;
    bool has_overlap = false;

    void build(const std::vector<int32_t>& special, const std::vector<std::string>& tokens) {
        std::unordered_map<int32_t, size_t> rank;
        rank.reserve(special.size());
        for (size_t i = 0; i < special.size(); ++i) {
            const int32_t sid = special[i];
            rank[sid] = i;
            if (!tokens[sid].empty()) by_first[static_cast<uint8_t>(tokens[sid][0])].push_back(sid);
        }
        has_overlap = detect_overlap(special, tokens, rank);
    }

    bool suffix_overlaps(std::string_view a, size_t i, const std::vector<std::string>& tokens,
                         const std::unordered_map<int32_t, size_t>& rank) const {
        for (size_t p = 1; p < a.size(); ++p) {
            const std::string_view suf = a.substr(p);
            for (int32_t bid : by_first[static_cast<uint8_t>(a[p])]) {
                if (rank.at(bid) < i && std::string_view(tokens[bid]).starts_with(suf)) return true;
            }
        }
        return false;
    }

    bool detect_overlap(const std::vector<int32_t>& special, const std::vector<std::string>& tokens,
                        const std::unordered_map<int32_t, size_t>& rank) const {
        for (size_t i = 0; i < special.size(); ++i) {
            if (suffix_overlaps(tokens[special[i]], i, tokens, rank)) return true;
        }
        return false;
    }

    int32_t match_at(std::string_view text, size_t pos, const std::vector<std::string>& tokens,
                     const std::vector<int32_t>& types, bool user_only) const {
        const auto& bucket = by_first[static_cast<uint8_t>(text[pos])];
        if (bucket.empty()) return -1;
        const std::string_view rem = text.substr(pos);
        for (int32_t sid : bucket) {
            if (user_only && types[sid] != 4) continue;  // T_USER == 4 in ggml_token_type
            if (rem.starts_with(tokens[sid])) return sid;
        }
        return -1;
    }
};

inline void split_around_special(std::string_view text, const SpecialFrag& f, const std::string& st, int32_t sid,
                                 std::vector<SpecialFrag>& next) {
    size_t off = f.off, len = f.len;
    while (true) {
        const size_t m = text.substr(0, off + len).find(st, off);
        if (m == std::string_view::npos) {
            if (len) next.push_back({-1, off, len});
            return;
        }
        if (m > off) next.push_back({-1, off, m - off});
        next.push_back({sid, 0, 0});
        const size_t r = m + st.size();
        len = off + len - r;
        off = r;
    }
}

}  // namespace tona::detail
