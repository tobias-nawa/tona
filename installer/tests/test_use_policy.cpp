// The use policy of a model: accepted, declined, changed text and an unreachable publisher decide whether the download
// may start, and what is recorded next to the model files.
#include <filesystem>
#include <fstream>
#include <string>

#include "core/use_policy.h"
#include "nlohmann/json.hpp"
#include "tests/test_support.h"
#include "tests/update_testkit.h"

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

in::UsePolicy policy_of(const TestServer& s) {
    return {"Model Acceptable Use Policy", "http://127.0.0.1:" + std::to_string(s.port()) + "/policy"};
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
}

void test_accept_records_and_opens_the_gate(const fs::path& dir) {
    const in::CatalogEntry e = entry();
    TestServer srv;
    srv.set("/policy", Route(std::string("Do not misuse the model.\x1b[31m\n")));
    const std::string models = (dir / "accept").string();
    const in::UsePolicy p = policy_of(srv);
    const std::string before = in::policy_gate(e, p, models, source_of(srv));
    EXPECT(has(before, "has not been accepted yet") && has(before, "tona accept mini"));
    std::string shown;
    int asked = 0;
    EXPECT(in::accept_policy(e, p, models, source_of(srv), {"weaker at Rust"}, answering(true, shown, asked)).empty());
    EXPECT(asked == 1 && has(shown, "Do not misuse the model.") && !has(shown, "\x1b"));
    EXPECT(has(shown, "Tona does not host them") && has(shown, "responsible for passing the policy on"));
    EXPECT(has(shown, "weaker at Rust") && has(shown, "Licence: Apache-2.0"));
    const nlohmann::json j = recorded(models);
    EXPECT(j.value("policy_url", "") == p.url && j.value("model", "") == "mini" && j.value("repo", "") == "org/mini");
    EXPECT(j.value("revision", "") == e.revision && j.value("policy_sha256", "").size() == 64);
    EXPECT(j.value("accepted_at", "").size() == 20 && j.value("accepted_at", "").ends_with("Z"));
    EXPECT(in::policy_gate(e, p, models, source_of(srv)).empty());
    EXPECT(in::accept_policy(e, p, models, source_of(srv), {}, answering(true, shown, asked)).empty() && asked == 1);
}

void test_decline_records_nothing(const fs::path& dir) {
    const in::CatalogEntry e = entry();
    TestServer srv;
    srv.set("/policy", Route(std::string("Terms.\n")));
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
    srv.set("/policy", Route(std::string("Version one.\n")));
    const std::string models = (dir / "changed").string();
    const in::UsePolicy p = policy_of(srv);
    std::string shown;
    int asked = 0;
    EXPECT(in::accept_policy(e, p, models, source_of(srv), {}, answering(true, shown, asked)).empty());
    const std::string first = in::accepted_hash(e, p, models);
    srv.set("/policy", Route(std::string("Version two, stricter.\n")));
    EXPECT(in::check_policy(e, p, models, source_of(srv)).state == in::PolicyState::Changed);
    EXPECT(has(in::policy_gate(e, p, models, source_of(srv)), "changed since you accepted it"));
    shown.clear();
    EXPECT(in::accept_policy(e, p, models, source_of(srv), {}, answering(true, shown, asked)).empty() && asked == 2);
    EXPECT(has(shown, "The policy changed") && has(shown, "Version two, stricter."));
    EXPECT(in::accepted_hash(e, p, models) != first && in::policy_gate(e, p, models, source_of(srv)).empty());
    // another policy address: an acceptance of the old one does not carry over
    in::UsePolicy other = p;
    other.url += "?v=2";
    srv.set("/policy?v=2", Route(std::string("Version two, stricter.\n")));
    EXPECT(in::check_policy(e, other, models, source_of(srv)).state != in::PolicyState::Accepted);
}

void test_offline(const fs::path& dir) {
    const in::CatalogEntry e = entry();
    const std::string models = (dir / "offline").string();
    std::string shown;
    int asked = 0;
    in::UsePolicy p;
    {
        TestServer srv;
        srv.set("/policy", Route(std::string("Terms.\n")));
        p = policy_of(srv);
        // a publisher that does not answer and no acceptance: nothing to show, nothing to accept
        EXPECT(in::accept_policy(e, p, models, source_of(srv), {}, answering(true, shown, asked)).empty());
    }  // the server is gone: connection refused
    in::ModelSource src;
    src.fetch.allow_http_loopback = true;
    src.fetch.connect_seconds = 2;
    src.fetch.read_seconds = 2;
    src.attempts = 1;
    EXPECT(in::check_policy(e, p, models, src).state == in::PolicyState::Accepted);  // the last acceptance holds
    EXPECT(in::policy_gate(e, p, models, src).empty());
    const std::string fresh = (dir / "fresh").string();
    EXPECT(in::check_policy(e, p, fresh, src).state == in::PolicyState::Unreachable);
    EXPECT(has(in::policy_gate(e, p, fresh, src), "cannot be fetched"));
    EXPECT(has(in::accept_policy(e, p, fresh, src, {}, answering(true, shown, asked)), "cannot be shown and accepted"));
    EXPECT(!fs::exists(fs::path(fresh) / "mini" / in::kPolicyFile));
}

}  // namespace

int main() {
    return run("use_policy", [] {
        TempDir dir("use-policy");
        test_no_policy_never_blocks(dir.path());
        test_accept_records_and_opens_the_gate(dir.path());
        test_decline_records_nothing(dir.path());
        test_changed_text_asks_again(dir.path());
        test_offline(dir.path());
    });
}
