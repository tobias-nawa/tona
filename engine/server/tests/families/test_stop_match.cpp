// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// find_new_stop: matching only the tail of the pending text must agree with a full search.
#include <random>
#include <string>
#include <vector>

#include "server/scheduler/stop_match.h"
#include "testing/test_support.h"

using tona::server::find_new_stop;

namespace {

void test_matches_inside_and_across_pieces() {
    const std::vector<std::string> stops = {"END", "", "STOP"};
    size_t idx = 99;
    // Stop wholly inside the new piece
    EXPECT(find_new_stop("abcSTOP", 4, 4, stops, idx) == 3 && idx == 2);
    // Stop split across the held-back text and the new piece
    EXPECT(find_new_stop("abcEN"
                         "D",
                         1, 4, stops, idx) == 5 - 2 &&
           idx == 0);
    // No match, and the empty stop never matches
    EXPECT(find_new_stop("abc", 3, 4, stops, idx) == std::string::npos);
    EXPECT(find_new_stop("", 0, 0, stops, idx) == std::string::npos);
}

void test_old_text_is_not_searched() {
    // A stop that lies fully before the window was ruled out by an earlier token, so it is not reported again.
    size_t idx = 0;
    const std::string pend = "STOP" + std::string(100, 'x');
    EXPECT(find_new_stop(pend, 1, 4, {"STOP"}, idx) == std::string::npos);
}

void test_agrees_with_full_search_token_by_token() {
    const std::string text =
        "hello wor"
        "ld END tail";
    const std::vector<std::string> stops = {"END"};
    for (size_t piece = 1; piece <= 5; ++piece) {
        std::string pend;
        size_t found = std::string::npos, idx = 0;
        for (size_t i = 0; i < text.size() && found == std::string::npos; i += piece) {
            const std::string p = text.substr(i, piece);
            pend += p;
            found = find_new_stop(pend, p.size(), 3, stops, idx);
        }
        EXPECT(found == text.find("END"));
    }
}

// The earliest occurrence wins whatever the list order; the longest stop wins a tie in position
void test_earliest_stop_wins() {
    size_t idx = 99;
    EXPECT(find_new_stop("a END b STOP", 12, 4, {"STOP", "END"}, idx) == 2 && idx == 1);
    EXPECT(find_new_stop("a END b STOP", 12, 4, {"END", "STOP"}, idx) == 2 && idx == 0);
    EXPECT(find_new_stop("xENDING", 7, 6, {"END", "ENDING"}, idx) == 1 && idx == 1);
    EXPECT(find_new_stop("xENDING", 7, 6, {"ENDING", "END"}, idx) == 1 && idx == 0);
}

// Against a brute-force "earliest occurrence of any stop, the longest on a tie" over random strings
void test_matches_brute_force() {
    std::mt19937 rng(11);
    for (int round = 0; round < 3000; ++round) {
        std::string text;
        for (size_t n = rng() % 30; n > 0; --n) text += (char)('a' + rng() % 3);
        std::vector<std::string> stops;
        size_t longest = 0;
        for (size_t k = rng() % 5; k > 0; --k) {
            std::string s;
            for (size_t n = 1 + rng() % 4; n > 0; --n) s += (char)('a' + rng() % 3);
            longest = std::max(longest, s.size());
            stops.push_back(s);
        }
        size_t want_pos = std::string::npos, want_len = 0;
        for (const auto& s : stops) {
            const size_t p = text.find(s);
            if (p == std::string::npos) continue;
            if (want_pos == std::string::npos || p < want_pos || (p == want_pos && s.size() > want_len))
                want_pos = p, want_len = s.size();
        }
        size_t idx = 0;
        const size_t got = find_new_stop(text, text.size(), longest, stops, idx);
        EXPECT(got == want_pos);
        if (got != std::string::npos)
            EXPECT(stops[idx].size() == want_len && text.compare(got, want_len, stops[idx]) == 0);
    }
}

}  // namespace

int main() {
    return tona::test::run("test_stop_match", [] {
        test_matches_inside_and_across_pieces();
        test_old_text_is_not_searched();
        test_agrees_with_full_search_token_by_token();
        test_earliest_stop_wins();
        test_matches_brute_force();
    });
}
