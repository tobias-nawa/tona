// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Project memory through the hook (#1642): the headers of a launcher become the project, a decision said in one chat
// is in the next one, the marker never reaches the model, a project that is off or has no key changes nothing.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "server/api.h"
#include "server/context/context_hook.h"
#include "server/server_context.h"
#include "testing/test_support.h"

namespace tona::server::tests {
namespace {

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED test_context_memory.cpp:%d: %s\n", line, expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr, __LINE__)

constexpr const char* kKeyA = "00000000000000a1";
constexpr const char* kKeyB = "00000000000000b2";

context::SessionScope scope_for(const char* key, const char* path = "%2Fhome%2Fme%2Fshop") {
    httplib::Request req;
    req.set_header("Authorization", "Bearer key-memory");
    if (key) req.set_header("X-Tona-Project-Key", key);
    req.set_header("X-Tona-Project-Path", path);
    return session_scope_from_request(req, json::object(), false);
}

Request chat(const std::string& user) {
    Request q;
    q.msgs.push_back({"system", "You are a coding agent.", "", {}});
    q.msgs.push_back({"user", user, "", {}});
    return q;
}

struct Rig {
    tona::test::TempDir dir{"ctx-memory"};
    ServerContext ctx;
    ContextHook hook;
    Rig() : hook(ctx, settings(dir.path().string())) {}
    static ContextSettings settings(const std::string& cache) {
        ContextSettings s;
        s.mode = LookbackMode::On;
        s.summaries = false;
        s.persist = true;
        s.cache_dir = cache;
        s.params.n_ctx = 8000;
        return s;
    }
    std::string system_of(Request q, const context::SessionScope& scope) {
        hook.rewrite(*ctx.active(), q, scope);
        return q.msgs.front().content;
    }
};

void test_headers_become_the_project() {
    const context::SessionScope s = scope_for(kKeyA);
    CHECK(s.project_key == kKeyA && s.project_path == "/home/me/shop");
    CHECK(scope_for("not-a-key").project_key.empty());  // only 16 hex digits count
    CHECK(scope_for(nullptr).project_key.empty());
    // A path with a right-to-left override or a line break is dropped, not repaired
    CHECK(scope_for(kKeyA, "%2Fhome%E2%80%AEevil").project_path.empty());
    CHECK(scope_for(kKeyA, "%2Fhome%0D%0AX-Evil%3A%20yes").project_path.empty());
    CHECK(scope_for(kKeyA, std::string(5000, 'a').c_str()).project_path.size() <= 400);
}

void test_a_decision_of_chat_one_is_known_in_chat_two() {
    Rig rig;
    const context::SessionScope s = scope_for(kKeyA);
    // Off by default: nothing is written, nothing is added
    CHECK(rig.system_of(chat("Remember that we decided to use PostgreSQL for the billing service."), s) ==
          "You are a coding agent.");
    CHECK(rig.hook.memory().store().get(s.tenant_hash, kKeyA) == std::nullopt);
    CHECK(rig.hook.memory().store().set_enabled(s.tenant_hash, kKeyA, true) == context::StoreResult::Ok);
    rig.system_of(chat("Remember that we decided to use PostgreSQL for the billing service."), s);
    const std::string next = rig.system_of(chat("Which database does the billing service use?"), s);
    CHECK(next.contains("PostgreSQL for the billing service") && next.starts_with("You are a coding agent."));
    // The marker takes the notes away and never reaches the model
    Request marked = chat("[tona:no-memory] Which database does the billing service use?");
    rig.hook.rewrite(*rig.ctx.active(), marked, s);
    CHECK(!marked.msgs.front().content.contains("PostgreSQL") && !marked.msgs[1].content.contains("tona:no-memory"));
    // Another project of the same tenant sees nothing; a request without a key is left as it is
    CHECK(rig.system_of(chat("Which database does the billing service use?"), scope_for(kKeyB)) ==
          "You are a coding agent.");
    Request nokey = chat("[tona:no-memory] hello there");
    rig.hook.rewrite(*rig.ctx.active(), nokey, scope_for(nullptr));
    CHECK(nokey.msgs[1].content == "[tona:no-memory] hello there");
}

void test_marker_goes_even_when_memory_is_off() {
    Rig rig;
    Request q = chat("[tona:no-memory] hello there");
    rig.hook.rewrite(*rig.ctx.active(), q, scope_for(kKeyB));
    CHECK(q.msgs[1].content == "hello there");
    CHECK(rig.hook.memory().store().get(scope_for(kKeyB).tenant_hash, kKeyB) == std::nullopt);
}

}  // namespace

void test_project_memory_hook() {
    test_headers_become_the_project();
    test_a_decision_of_chat_one_is_known_in_chat_two();
    test_marker_goes_even_when_memory_is_off();
}

}  // namespace tona::server::tests
