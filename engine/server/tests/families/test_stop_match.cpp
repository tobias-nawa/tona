// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// find_new_stop: matching only the tail of the pending text must agree with a full search.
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

}  // namespace

int main() {
    return tona::test::run("test_stop_match", [] {
        test_matches_inside_and_across_pieces();
        test_old_text_is_not_searched();
        test_agrees_with_full_search_token_by_token();
    });
}
