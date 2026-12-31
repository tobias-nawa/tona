// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Job origin: headers and the working directory in the system prompt decide project, session and role.
#include <deque>
#include <memory>
#include <string>
#include <string_view>

#include "base/io/httplib_include.h"
#include "server/job.h"
#include "testing/test_support.h"

using tona::server::Job;
using tona::server::json;

namespace {

httplib::Request request(std::initializer_list<std::pair<const char*, const char*>> headers) {
    httplib::Request r;
    for (const auto& [k, v] : headers) r.set_header(k, v);
    return r;
}

void test_priorities_and_ids() {
    Job a, b;
    EXPECT(b.id == a.id + 1);
    a.role = "auxiliary", b.role = "subagent";
    Job main_job;
    EXPECT(a.prio() < main_job.prio() && main_job.prio() < b.prio());
}

// The warm-up is the last priority, and the queue hands it out only when nothing else runs
void test_warm_up_queue() {
    using JobPtr = std::shared_ptr<Job>;
    auto make = [](const char* role, bool warm) {
        auto j = std::make_shared<Job>();
        j->role = role, j->warm = warm;
        return j;
    };
    const JobPtr sub = make("subagent", false), warm = make("warm", true), mainj = make("main", false);
    EXPECT(warm->prio() > sub->prio() && sub->prio() > mainj->prio());
    std::deque<JobPtr> q;
    EXPECT(tona::server::next_job(q, false) == q.end());
    q = {warm};
    EXPECT(tona::server::next_job(q, true) == q.end());  // something runs: the warm-up waits
    EXPECT(tona::server::next_job(q, false) == q.begin());
    q = {warm, sub, mainj};
    EXPECT(*tona::server::next_job(q, true) == mainj);  // a real request goes first, also while something runs
    q = {warm, sub};
    EXPECT(*tona::server::next_job(q, true) == sub && *tona::server::next_job(q, false) == sub);
    const JobPtr main2 = make("main", false);
    q = {mainj, main2};
    EXPECT(*tona::server::next_job(q, false) == mainj);  // in order within a level
}

// A job with images never enters at a prefill slice boundary, however urgent: it waits for a prefill of its own
void test_slice_skips_images() {
    using JobPtr = std::shared_ptr<Job>;
    auto text = std::make_shared<Job>(), image = std::make_shared<Job>();
    image->role = "main", text->role = "subagent";
    image->spans.resize(1);
    std::deque<JobPtr> q = {image, text};
    const auto always = [](const Job&) { return true; };
    EXPECT(*tona::server::next_slice_job(q, 2, 2, always) == text);
    q = {image};
    EXPECT(tona::server::next_slice_job(q, 2, 2, always) == q.end());
}

void test_push_keeps_order() {
    Job j;
    j.push("a");
    j.push("b");
    EXPECT(j.pieces.size() == 2 && j.pieces[0] == "a" && j.pieces[1] == "b");
}

void test_role_from_headers() {
    Job j;
    tona::server::tag_origin(j, request({{"x-claude-code-session-id", "s1"}}), json::object());
    EXPECT(j.session == "s1" && j.agent.empty() && j.role == "main");
    Job sub;
    tona::server::tag_origin(sub, request({{"x-claude-code-agent-id", "ag"}}), json::object());
    EXPECT(sub.agent == "ag" && sub.role == "subagent");
    Job aux;
    tona::server::tag_origin(
        aux, request({{"x-claude-code-request-class", "auxiliary"}, {"x-claude-code-agent-id", "ag"}}), json::object());
    EXPECT(aux.role == "auxiliary");
    Job odd;
    tona::server::tag_origin(odd, request({{"x-claude-code-request-class", "other"}}), json::object());
    EXPECT(odd.role == "main");

    // Generic X-Tona-* headers work alongside and take precedence over x-claude-code-* headers
    Job generic;
    tona::server::tag_origin(generic,
                             request({{"X-Tona-Session", "ts1"},
                                      {"X-Tona-Agent", "opencode"},
                                      {"X-Tona-Role", "main"},
                                      {"x-claude-code-session-id", "old"}}),
                             json::object());
    EXPECT(generic.session == "ts1" && generic.agent == "opencode" && generic.role == "main");

    Job generic_aux;
    tona::server::tag_origin(generic_aux, request({{"X-Tona-Role", "auxiliary"}}), json::object());
    EXPECT(generic_aux.role == "auxiliary");

    Job generic_sub;
    tona::server::tag_origin(generic_sub, request({{"X-Tona-Agent", "worker-1"}}), json::object());
    EXPECT(generic_sub.agent == "worker-1" && generic_sub.role == "subagent");
}

void test_project_from_header_or_system_prompt() {
    Job h;
    tona::server::tag_origin(h, request({{"x-tona-project", "from-header"}}),
                             json::parse(R"({"system": "Primary working directory: /home/u/other"})"));
    EXPECT(h.project == "from-header");

    Job s;
    tona::server::tag_origin(
        s, request({}),
        json::parse(R"({"system": [{"type": "text", "text": "x\nPrimary working directory: /home/u/proj/ \nmore"}]})"));
    EXPECT(s.project == "proj");

    Job m;
    tona::server::tag_origin(m, request({}), json::parse(R"({"messages": [{"role": "user", "content": "hi"},
        {"role": "system", "content": "Primary working directory: /srv/app\r\n"}]})"));
    EXPECT(m.project == "app");

    Job none;
    tona::server::tag_origin(none, request({}), json::parse(R"({"system": 5, "messages": [5, {"role": "system"}]})"));
    EXPECT(none.project.empty());
}

// The label of a log row comes from a client: no control characters, brackets or long names in it, and the refusal row
// carries the same name as the engine's Request row
// A restore that copies rows says "from RAM"; a backend that computes the conversation again says "replayed", and its
// time is no copy from the file (found on the CPU backend: 222 s were labeled "from RAM")
void test_restore_label_names_a_replay() {
    Job j;
    j.info.slot = 1, j.info.swap_ms = 12;
    EXPECT(tona::server::describe_slot(j, 1, 0) == ", conversation from RAM in 12 ms");
    j.info.replayed = true;
    EXPECT(tona::server::describe_slot(j, 1, 0) == ", conversation replayed in 12 ms");
    j.info.mapped = true, j.info.disk_ms = 3, j.info.swap_ms = 222000;
    EXPECT(tona::server::describe_slot(j, 1, 0) == ", conversation replayed in 222000 ms, from the SSD in 3 ms");
    j.info.replayed = false;
    EXPECT(tona::server::describe_slot(j, 1, 0) == ", from the SSD in 222003 ms");
}

void test_log_label_and_refused_row() {
    using tona::server::log_label;
    using tona::server::refused_row;
    EXPECT(log_label("proj") == "proj");
    EXPECT(log_label(std::string_view("a\x1b[31mb\nc\x7f", 10)) == "a_31mbc");
    EXPECT(log_label(std::string(500, 'x')).size() == 128);
    const std::string wide = std::string(127, 'x') + "\xC3\xA4";  // an umlaut would end at byte 129
    EXPECT(log_label(wide) == std::string(127, 'x'));
    // httplib refuses control characters in a header; the working directory in the system prompt is JSON and may hold
    // any
    Job j;
    tona::server::tag_origin(j, request({{"x-tona-session", "sid[7]"}}),
                             json::parse(R"({"system": "Primary working directory: /home/u/p\u001b[31mx\n"})"));
    EXPECT(j.project == "p_31mx" && j.session == "sid_7_");
    Job hdr;
    tona::server::tag_origin(hdr, request({{"x-tona-project", "name]with[brackets"}}), json::object());
    EXPECT(hdr.project == "name_with_brackets");
    const std::string row = refused_row(j, 93000, 92901);
    EXPECT(row == "Request [p_31mx]: refused, 93000 prompt tokens, 92901 maximum");
    j.role = "subagent";
    EXPECT(refused_row(j, 1, 2) == "Request [p_31mx, subagent]: refused, 1 prompt tokens, 2 maximum");
    Job none;
    EXPECT(refused_row(none, 1, 2) == "Request: refused, 1 prompt tokens, 2 maximum");
    // The row of a request the client left in its prefill: the position, the size of the prompt, and no content
    j.prompt = {5, 6, 7, 8};
    EXPECT(tona::server::stopped_row(j, 2) ==
           "Request [p_31mx, subagent]: stopped after 2 of 4 prompt tokens: the client left");
    EXPECT(tona::server::stopped_row(j, 99).contains("4 of 4"));
}

}  // namespace

int main() {
    return tona::test::run("test_job", [] {
        test_priorities_and_ids();
        test_warm_up_queue();
        test_slice_skips_images();
        test_push_keeps_order();
        test_role_from_headers();
        test_project_from_header_or_system_prompt();
        test_restore_label_names_a_replay();
        test_log_label_and_refused_row();
    });
}
