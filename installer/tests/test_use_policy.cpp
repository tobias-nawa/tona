// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The use policy of a model: accepted, declined, changed text and an unreachable publisher decide whether the download
// may start, and what is recorded next to the model files.
#include <filesystem>
#include <fstream>
#include <string>

#include "core/policy/use_policy.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"
#include "update/tests/update_testkit.h"

namespace fs = std::filesystem;
namespace in = tona::install;
using namespace tona::test;

namespace {

bool has(const std::string& text, const std::string& part) { return text.contains(part); }

in::CatalogEntry entry() {
    in::CatalogEntry e;
    e.id = "mini", e.kind = "model", e.repo = "org/mini", e.revision = std::string(40, 'b');
    e.license = "Apache-2.0";
    return e;
}

in::ModelSource source_of(const TestServer& s) {
    in::ModelSource src;
    src.base = "http://127.0.0.1:" + std::to_string(s.port());
    src.fetch.allow_http_loopback = true;
    src.fetch.connect_seconds = 3;
    src.fetch.read_seconds = 5;
    src.attempts = 1;
    src.token = "";
    return src;
}

const char* kText = "Do not misuse the model. Do not break the law.";

// What a reviewer read: the hash of the normalized text and the day
in::UsePolicy policy_of(const TestServer& s, const std::string& read_text = kText) {
    return {"Model Acceptable Use Policy", "http://127.0.0.1:" + std::to_string(s.port()) + "/policy",
            in::policy_hash(read_text), "2026-11-30"};
}

// The page as a browser gets it: frame, script with a changing nonce, the policy text
std::string page(const std::string& nonce, const std::string& body = kText) {
    return "<html><head><style>p{margin:0}</style><script>var n='" + nonce +
           "';</script></head><body><nav>Home Docs "
           "Blog</nav><main><p>" +
           body + "</p></main><footer>Cookie settings " + nonce + "</footer></body></html>";
}

in::AcceptIo answering(bool yes, std::string& shown, int& asked) {
    return {[&](const std::string& t) { shown += t; }, [&asked, yes](const std::string&) { return ++asked, yes; }};
}

nlohmann::json recorded(const fs::path& models) {
    std::ifstream f(models / "mini" / in::kPolicyFile);
    return nlohmann::json::parse(f, nullptr, false);
}

void test_no_policy_never_blocks(const fs::path& dir) {
    const in::CatalogEntry e = entry();
    EXPECT(in::use_policy_of(e).url.empty());  // not in the offer data
    TestServer srv;
    EXPECT(in::policy_gate(e, {}, dir.string(), source_of(srv)).empty());
    EXPECT(in::check_policy(e, {}, dir.string(), source_of(srv)).state == in::PolicyState::NoPolicy);
    EXPECT(in::policy_start_gate(e, {}, dir.string()).empty());
}

void test_normalized_text() {
    EXPECT(in::normalize_policy(page("a")) == kText);
    EXPECT(in::normalize_policy(page("b")) == in::normalize_policy(page("zzz")));  // nonce and cookie text are frame
    EXPECT(in::normalize_policy("A &amp; B&nbsp;&lt;c&gt;\n\n  d\x01") == "A & B <c> d");
    // doctype, head with the title, a header block, numeric entities (160 is a plain space, 8217 a right quote)
    EXPECT(in::normalize_policy("<!DOCTYPE html><html><head><title>T</title></head><body><header>H</header>"
                                "<p>x&#160;y&#8217;z &#x41;</p></body></html>") == "x y\xe2\x80\x99z A");
    EXPECT(in::policy_hash("Do not misuse the model.\n\nDo not break the law.\n") == in::policy_hash(kText));
    EXPECT(in::policy_hash("one") != in::policy_hash("two"));
}

void test_accept_records_and_opens_the_gate(const fs::path& dir) {
    const in::CatalogEntry e = entry();
    TestServer srv;
    srv.set("/policy", Route(page("n1")));
    const std::string models = (dir / "accept").string();
    const in::UsePolicy p = policy_of(srv);
    const std::string before = in::policy_gate(e, p, models, source_of(srv));
    EXPECT(has(before, "has not been accepted yet") && has(before, "tona accept mini"));
    std::string shown;
    int asked = 0;
    EXPECT(in::accept_policy(e, p, models, source_of(srv), {"weaker at Rust"}, answering(true, shown, asked)).empty());
    EXPECT(asked == 1 && has(shown, kText) && !has(shown, "<script>") && !has(shown, "changed since"));
    EXPECT(has(shown, "Tona does not host them") && has(shown, "responsible for passing the policy on"));
    EXPECT(has(shown, "weaker at Rust") && has(shown, "License: Apache-2.0"));
    const nlohmann::json j = recorded(models);
    EXPECT(j.value("policy_url", "") == p.url && j.value("model", "") == "mini" && j.value("repo", "") == "org/mini");
    EXPECT(j.value("revision", "") == e.revision && j.value("policy_sha256", "") == in::policy_hash(kText));
    EXPECT(j.value("accepted_at", "").size() == 20 && j.value("accepted_at", "").ends_with('Z'));
    EXPECT(in::policy_gate(e, p, models, source_of(srv)).empty());
    // the page bytes change (nonce, cookie text) and the text does not: no new question
    srv.set("/policy", Route(page("n2-other-bytes")));
    EXPECT(in::check_policy(e, p, models, source_of(srv)).state == in::PolicyState::Accepted);
    EXPECT(in::accept_policy(e, p, models, source_of(srv), {}, answering(true, shown, asked)).empty() && asked == 1);
}

void test_decline_records_nothing(const fs::path& dir) {
    const in::CatalogEntry e = entry();
    TestServer srv;
    srv.set("/policy", Route(page("n")));
    const std::string models = (dir / "decline").string();
    std::string shown;
    int asked = 0;
    const std::string err =
        in::accept_policy(e, policy_of(srv), models, source_of(srv), {}, answering(false, shown, asked));
    EXPECT(has(err, "declined") && asked == 1 && !fs::exists(fs::path(models) / "mini" / in::kPolicyFile));
    EXPECT(!in::policy_gate(e, policy_of(srv), models, source_of(srv)).empty());
    const in::AcceptIo no_terminal{[&](const std::string&) {}, {}};  // no way to ask: never accepts
    EXPECT(has(in::accept_policy(e, policy_of(srv), models, source_of(srv), {}, no_terminal), "declined"));
    EXPECT(!fs::exists(fs::path(models) / "mini" / in::kPolicyFile));
}

void test_changed_text_asks_again(const fs::path& dir) {
    const in::CatalogEntry e = entry();
    TestServer srv;
    srv.set("/policy", Route(page("n")));
    const std::string models = (dir / "changed").string();
    const in::UsePolicy p = policy_of(srv);  // the reviewer read the text as it is now
    std::string shown;
    int asked = 0;
    EXPECT(in::accept_policy(e, p, models, source_of(srv), {}, answering(true, shown, asked)).empty());
    const std::string first = in::accepted_hash(e, p, models);
    // the publisher changes the text: the live hash differs from the one accepted and from the one reviewed
    srv.set("/policy", Route(page("n", "Version two, stricter.")));
    const in::PolicyCheck c = in::check_policy(e, p, models, source_of(srv));
    EXPECT(c.state == in::PolicyState::Changed && c.changed_since_read && has(c.now.text, "Version two, stricter."));
    EXPECT(has(in::policy_gate(e, p, models, source_of(srv)), "changed since you accepted it"));
    shown.clear();
    EXPECT(in::accept_policy(e, p, models, source_of(srv), {}, answering(true, shown, asked)).empty() && asked == 2);
    EXPECT(has(shown, "The policy changed since you accepted it") && has(shown, "changed since 2026-11-30"));
    EXPECT(has(shown, "Version two, stricter."));
    EXPECT(in::accepted_hash(e, p, models) != first && in::policy_gate(e, p, models, source_of(srv)).empty());
    EXPECT(in::policy_start_gate(e, p, models).empty());  // the live text is the one accepted
    // another policy address: an acceptance of the old one does not carry over
    in::UsePolicy other = p;
    other.url += "?v=2";
    srv.set("/policy?v=2", Route(page("n")));
    EXPECT(in::check_policy(e, other, models, source_of(srv)).state != in::PolicyState::Accepted);
}

in::ModelSource dead_source() {
    in::ModelSource src;
    src.fetch.allow_http_loopback = true;
    src.fetch.connect_seconds = 2;
    src.fetch.read_seconds = 2;
    src.attempts = 1;
    return src;
}

// Without the publisher: an acceptance holds; without one there is no text to show and nothing to accept
void test_offline(const fs::path& dir) {
    const in::CatalogEntry e = entry();
    const std::string models = (dir / "offline").string();
    std::string shown;
    int asked = 0;
    in::UsePolicy p;
    {
        TestServer srv;
        srv.set("/policy", Route(page("n")));
        p = policy_of(srv);
        EXPECT(in::accept_policy(e, p, models, source_of(srv), {}, answering(true, shown, asked)).empty());
    }  // the server is gone: connection refused
    EXPECT(in::check_policy(e, p, models, dead_source()).state == in::PolicyState::Accepted);  // the acceptance holds
    EXPECT(in::policy_gate(e, p, models, dead_source()).empty());
    const std::string fresh = (dir / "fresh").string();
    EXPECT(in::check_policy(e, p, fresh, dead_source()).state == in::PolicyState::Unreachable);
    EXPECT(has(in::policy_gate(e, p, fresh, dead_source()), "cannot be fetched"));
    EXPECT(has(in::accept_policy(e, p, fresh, dead_source(), {}, answering(true, shown, asked)),
               "cannot be shown and accepted"));
    EXPECT(asked == 1 && !fs::exists(fs::path(fresh) / "mini" / in::kPolicyFile));
}

// The start of a server reads the stored record only: it refuses an acceptance that a later check found outdated
void test_start_gate_without_network(const fs::path& dir) {
    const in::CatalogEntry e = entry();
    const std::string models = (dir / "start").string();
    EXPECT(has(in::policy_start_gate(e, in::UsePolicy{"P", "http://x/p", "", "d"}, models), "not accepted"));
    TestServer srv;
    srv.set("/policy", Route(page("n")));
    const in::UsePolicy p = policy_of(srv);
    std::string shown;
    int asked = 0;
    EXPECT(in::accept_policy(e, p, models, source_of(srv), {}, answering(true, shown, asked)).empty());
    EXPECT(in::policy_start_gate(e, p, models).empty());
    srv.set("/policy", Route(page("n", "A new rule appeared.")));
    EXPECT(in::check_policy(e, p, models, source_of(srv)).state == in::PolicyState::Changed);  // stores what it saw
    EXPECT(has(in::policy_start_gate(e, p, models), "not accepted in its current form"));      // no network used here
    EXPECT(!has(in::policy_start_gate(e, p, models), "cannot be fetched"));
}

void test_wrong_typed_policy_record_does_not_throw(const fs::path& dir) {
    const in::CatalogEntry e = entry();
    TestServer srv;
    srv.set("/policy", Route(page("n")));
    const in::UsePolicy p = policy_of(srv);
    const fs::path models = dir / "typed";
    const fs::path rec_file = models / "mini" / in::kPolicyFile;
    fs::create_directories(rec_file.parent_path());

    // Non-string policy_url / policy_sha256 / last_seen_sha256 must never throw json::type_error
    std::ofstream(rec_file) << R"({"policy_url":null,"policy_sha256":123,"last_seen_sha256":[]})";
    EXPECT(in::accepted_hash(e, p, models.string()).empty());
    EXPECT(has(in::policy_start_gate(e, p, models.string()), "not accepted"));
    EXPECT(in::check_policy(e, p, models.string(), source_of(srv)).state == in::PolicyState::Changed);

    // Matching policy_url with wrong-typed hashes
    std::ofstream(rec_file) << R"({"policy_url":")" << p.url << R"(","policy_sha256":123,"last_seen_sha256":false})";
    EXPECT(in::accepted_hash(e, p, models.string()).empty());
    EXPECT(has(in::policy_start_gate(e, p, models.string()), "not accepted"));
    EXPECT(in::check_policy(e, p, models.string(), source_of(srv)).state == in::PolicyState::Changed);

    // Deeply nested record is rejected cleanly by safe_json_parse
    std::ofstream(rec_file) << std::string(100, '{') << std::string(100, '}');
    EXPECT(in::accepted_hash(e, p, models.string()).empty());
    EXPECT(has(in::policy_start_gate(e, p, models.string()), "not accepted"));
}

// The record lives in the model folder: with the files gone the start says so, not "not accepted"
void test_start_gate_names_missing_files_first(const fs::path& dir) {
    in::CatalogEntry e = entry();
    e.title = "Mini";
    in::ModelFile f;
    f.path = "mini.gguf";
    e.files.push_back(f);
    const in::UsePolicy p{"P", "http://x/p", "", "d"};
    const std::string models = (dir / "gate").string();

    const std::string missing = in::start_gate(e, p, models);  // no folder
    EXPECT(has(missing, "Mini: the model files are missing (") && has(missing, "mini"));
    EXPECT(has(missing, "Run tona setup, or choose another model with tona use <id>."));
    EXPECT(!has(missing, "not accepted"));

    fs::create_directories(fs::path(models) / "mini");  // the folder alone is no model
    EXPECT(has(in::start_gate(e, p, models), "the model files are missing"));

    std::ofstream(fs::path(models) / "mini" / "mini.gguf") << "x";
    EXPECT(has(in::start_gate(e, p, models), "not accepted"));  // files there, no record: the policy text
    EXPECT(!has(in::start_gate(e, p, models), "missing"));

    const std::string hash(64, 'a');
    std::ofstream(fs::path(models) / "mini" / in::kPolicyFile)
        << nlohmann::json{{"policy_url", p.url}, {"policy_sha256", hash}, {"last_seen_sha256", hash}}.dump();
    EXPECT(in::start_gate(e, p, models).empty());  // files and record

    EXPECT(in::start_gate(e, {}, (dir / "gate-none").string()).empty());  // no policy: nothing to gate
}

}  // namespace

int main() {
    return run("use_policy", [] {
        TempDir dir("use-policy");
        test_no_policy_never_blocks(dir.path());
        test_normalized_text();
        test_accept_records_and_opens_the_gate(dir.path());
        test_decline_records_nothing(dir.path());
        test_changed_text_asks_again(dir.path());
        test_offline(dir.path());
        test_start_gate_without_network(dir.path());
        test_wrong_typed_policy_record_does_not_throw(dir.path());
        test_start_gate_names_missing_files_first(dir.path());
    });
}
