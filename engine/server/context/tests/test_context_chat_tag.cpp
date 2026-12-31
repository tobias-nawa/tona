// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The chat tag of a request (#1644): the delete route finds what is stored for a chat by it.
#include <cstdio>
#include <cstdlib>

#include "base/io/httplib_include.h"
#include "context/chat_tag.h"
#include "server/context/context_hook.h"

namespace tona::server::tests {

namespace {

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED test_context_chat_tag.cpp:%d: %s\n", line, expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr, __LINE__)

}  // namespace

void test_chat_tag_from_headers() {
    json body = json::object();
    // From the session header, without the agent suffix
    httplib::Request with_session;
    with_session.set_header("Authorization", "Bearer key-alpha");
    with_session.set_header("X-Tona-Session", "tona-chat-42");
    with_session.set_header("X-Tona-Agent", "sub-1");
    CHECK(session_scope_from_request(with_session, body, true).chat_tag == tona::context::chat_tag_of("tona-chat-42"));
    // From X-Tona-Chat when the client sends no session key (a local chat); the key stays empty
    httplib::Request local_chat;
    local_chat.set_header("Authorization", "Bearer key-alpha");
    local_chat.set_header("X-Tona-Chat", "tona-chat-77");
    const auto sc_local = session_scope_from_request(local_chat, body, true);
    CHECK(sc_local.session_key.empty() && sc_local.chat_tag == tona::context::chat_tag_of("tona-chat-77"));
    CHECK(session_scope_from_request(httplib::Request{}, body, true).chat_tag == 0);
}

}  // namespace tona::server::tests
