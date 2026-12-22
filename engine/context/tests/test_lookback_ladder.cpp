// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Last resort of Lookback (#1637): sessions that the normal batch cannot shrink (one long turn, parallel calls, one
// result larger than the window, a large system prompt plus tools) still fit the window, keep every tool call and
// result pair, and leave the system prompt and the newest user message alone.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <set>
#include <string>
#include <vector>

#include "context/compactor.h"
#include "context/session.h"
#include "shape_session.h"

namespace {

using namespace tona::context;
using tona::context::shape_test::tokens_of;

void require(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr)

std::string body(const std::string& tag, size_t tokens) {
    std::string t = tag + "\n";
    size_t n = 0;
    while (t.size() < tokens * 4) {
        t += "line " + std::to_string(n) + " of " + tag + ": value = " + std::to_string(n * 7) + "\n";
        n++;
    }
    return t;
}

size_t g_ids = 0;

void step(std::vector<Message>& m, size_t calls, size_t result_tokens, const std::string& tag) {
    Message a{"assistant", "", "", {}};
    std::vector<Message> results;
    for (size_t k = 0; k < calls; k++) {
        const std::string id = "toolu_" + std::to_string(g_ids++);
        a.calls.push_back({id, "Read", {{"file_path", "src/" + tag + std::to_string(k) + ".cpp"}}});
        Message t{"tool", body(tag + std::to_string(k), result_tokens), "", {}};
        t.call_id = id;
        results.push_back(std::move(t));
    }
    m.push_back(std::move(a));
    for (auto& r : results) m.push_back(std::move(r));
}

// Every assistant message with calls is followed by exactly its results, and results appear nowhere else (valid for the
// Anthropic and OpenAI formats alike).
bool valid_structure(const std::vector<Message>& m) {
    for (size_t i = 0; i < m.size(); i++) {
        if (m[i].role == "tool") return false;
        if (m[i].role != "assistant" || m[i].calls.empty()) continue;
        std::set<std::string> want;
        for (const auto& c : m[i].calls) want.insert(c.id);
        size_t k = i + 1;
        std::set<std::string> got;
        while (k < m.size() && m[k].role == "tool") got.insert(m[k++].call_id);
        if (got != want || k - i - 1 != m[i].calls.size()) return false;
        i = k - 1;
    }
    return true;
}

struct Case {
    std::string name;
    size_t n_ctx = 0;
    size_t overhead = 0;
    std::vector<Message> msgs;
};

size_t total(const std::vector<Message>& m, size_t overhead) {
    size_t n = overhead;
    for (const auto& x : m) n += message_tokens(x, tokens_of);
    return n;
}

bool has_user(const std::vector<Message>& sent, const std::vector<Message>& orig) {
    size_t nu = orig.size();
    while (nu > 0 && !(orig[nu - 1].role == "user" && !orig[nu - 1].content.empty())) nu--;
    return nu > 0 && std::any_of(sent.begin(), sent.end(), [&](const Message& m) {
               return m.role == "user" && m.content == orig[nu - 1].content;
           });
}

void run_case(const Case& c, bool fits_expected, bool mask_tools = true) {
    SessionStore store(4, 6000);
    CompactParams p;
    p.n_ctx = c.n_ctx;
    p.reserved_output_tokens = c.n_ctx / 10;
    p.mask_tools = mask_tools;
    const size_t eff = effective_ctx(p);
    const Snapshot snap = store.observe(c.msgs, tokens_of, SessionScope{1, "s"});
    const Compacted r = compact(snap, c.msgs, c.overhead, p, tokens_of);
    const std::vector<Message>& sent = r.rewritten ? r.msgs : c.msgs;
    const size_t tokens = total(sent, c.overhead);
    std::printf("%s ctx=%zu raw=%zu sent=%zu eff=%zu masks=%zu clips=%zu dropped=%zu newest=%zu\n", c.name.c_str(),
                c.n_ctx, total(c.msgs, c.overhead), tokens, eff, r.ladder.masks, r.ladder.clips, r.ladder.dropped,
                r.ladder.newest_clips);
    std::fflush(stdout);
    CHECK(valid_structure(sent));
    if (!mask_tools && total(c.msgs, c.overhead) > eff) CHECK(r.ladder.clips + r.ladder.dropped > 0 || r.fresh);
    CHECK(sent.front().role == c.msgs.front().role && sent.front().content == c.msgs.front().content);
    CHECK(has_user(sent, c.msgs));
    CHECK(sent.back().role == c.msgs.back().role);
    if (fits_expected) {
        CHECK(tokens <= eff);
        if (total(c.msgs, c.overhead) > eff) CHECK(r.ladder.any() > 0 || r.masked_tools > 0 || r.fresh);
    } else {
        CHECK(tokens > eff);  // system and tools alone are too large: the server keeps its clear error
        CHECK(sent.front().content == c.msgs.front().content);
    }
}

std::vector<Message> base(size_t system_tokens) {
    return {{"system", body("system", system_tokens), "", {}}, {"user", "Fix every failing module in src.", "", {}}};
}

void test_all_windows() {
    for (const size_t ctx : {size_t{16384}, size_t{32768}, size_t{92901}}) {
        const size_t result = ctx / 12;
        {
            Case c{"sixty-calls", ctx, 1500, base(500)};
            for (int i = 0; i < 60; i++) step(c.msgs, 1, result, "s" + std::to_string(i) + "_");
            run_case(c, true);
        }
        {
            // Without masks the clip and drop steps carry the whole load.
            Case c{"sixty-calls-no-masks", ctx, 1500, base(500)};
            for (int i = 0; i < 60; i++) step(c.msgs, 1, result, "n" + std::to_string(i) + "_");
            run_case(c, true, false);
        }
        {
            Case c{"huge-result", ctx, 1500, base(500)};
            step(c.msgs, 1, 2 * ctx, "huge");
            run_case(c, true);
        }
        {
            Case c{"parallel", ctx, 1500, base(500)};
            step(c.msgs, 40, ctx / 20, "p");
            run_case(c, true);
        }
        {
            Case c{"half-overhead", ctx, ctx / 2, base(ctx / 20)};
            for (int i = 0; i < 40; i++) step(c.msgs, 1, result, "h" + std::to_string(i) + "_");
            run_case(c, true);
        }
        {
            Case c{"impossible", ctx, ctx, base(500)};
            step(c.msgs, 2, result, "i");
            run_case(c, false);
        }
    }
}

}  // namespace

int main() {
    try {
        test_all_windows();
        std::puts("test_lookback_ladder: all checks passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_lookback_ladder exception: %s\n", e.what());
        return 1;
    }
}
