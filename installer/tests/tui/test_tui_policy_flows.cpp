// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The use-policy prompt of `tona setup` driven by keys: the wizard asks before a model whose licence needs a yes, and
// the headless path refuses such a model until a person accepted it once. Usage: test_tui_policy_flows
#include <filesystem>
#include <string>

#include "core/policy/use_policy.h"
#include "headless.h"
#include "tests/tui/tui_driver.h"
#include "update/tests/update_testkit.h"

using namespace tona::test;
using namespace tona::test::tui;

namespace {

struct ScopedPolicySource {
    explicit ScopedPolicySource(in::PolicySource src) { in::set_policy_source(std::move(src)); }
    ~ScopedPolicySource() { in::set_policy_source({}); }
    ScopedPolicySource(const ScopedPolicySource&) = delete;
    ScopedPolicySource& operator=(const ScopedPolicySource&) = delete;
};

in::ModelSource loopback_policy_source(const TestServer& srv) {
    in::ModelSource src;
    src.base = "http://127.0.0.1:" + std::to_string(srv.port());
    src.fetch.allow_http_loopback = true;
    src.fetch.connect_seconds = 3;
    src.fetch.read_seconds = 5;
    src.attempts = 1;
    return src;
}

// Headless policy gate: non-interactive refuses unaccepted, interactive records acceptance, then non-interactive ok
void test_headless_policy_gate(const TestServer& srv, const std::string& body) {
    namespace fs = std::filesystem;
    TempDir dir("headless-policy");
    const std::string models_dir = (dir.path() / "models").string();
    in::Settings st;
    st.model = "inkling-2-mini-iq3_s";
    st.models = {"inkling-2-mini-iq3_s", "ornith-1.5-35b-a3b"};

    const in::AcceptIo no_tty{[](const std::string&) {}, {}};
    const std::string refused = in::ensure_headless_policies(st, models_dir, loopback_policy_source(srv), no_tty);
    EXPECT(refused.contains("inkling-2-mini-iq3_s") && refused.contains("tona accept"));
    EXPECT(!fs::exists(fs::path(models_dir) / "inkling-2-mini-iq3_s" / in::kPolicyFile));

    std::string shown;
    const in::AcceptIo decline{[&](const std::string& t) { shown += t; }, [](const std::string&) { return false; }};
    EXPECT(in::ensure_headless_policies(st, models_dir, loopback_policy_source(srv), decline).contains("declined"));
    EXPECT(shown.contains(body));
    EXPECT(!fs::exists(fs::path(models_dir) / "inkling-2-mini-iq3_s" / in::kPolicyFile));

    const in::AcceptIo accept{[](const std::string&) {}, [](const std::string&) { return true; }};
    EXPECT(in::ensure_headless_policies(st, models_dir, loopback_policy_source(srv), accept).empty());
    EXPECT(fs::exists(fs::path(models_dir) / "inkling-2-mini-iq3_s" / in::kPolicyFile));
    EXPECT(in::ensure_headless_policies(st, models_dir, loopback_policy_source(srv), no_tty).empty());
}

void test_policy_prompt_and_headless_gate() {
    namespace fs = std::filesystem;
    const std::string body = "Use this model responsibly and follow local laws.";
    TestServer srv;
    srv.set("/policy", Route("<html><body><main><p>" + body + "</p></main></body></html>"));
    const std::string url = "http://127.0.0.1:" + std::to_string(srv.port()) + "/policy";
    const in::UsePolicy policy{"Model Acceptable Use Policy", url, in::policy_hash(body), "2026-11-30"};
    // Unreachable policy cannot be accepted and returns cleanly to Step 2 on Esc
    {
        const ScopedPolicySource dead([&](const in::CatalogEntry& e) {
            return e.id == "inkling-2-mini-iq3_s"
                       ? in::UsePolicy{"Model Acceptable Use Policy", "http://127.0.0.1:1/policy", "", "2026-11-30"}
                       : in::UsePolicy{};
        });
        Session s(amd_pc(), "tui-policy-dead");
        s.wizard().set_policy_model_source(loopback_policy_source(srv));
        s.keys("down space enter enter");
        SEE(s, "Licenses");
        SEE(s, "could not be fetched");
        SEE(s, "untick Inkling 2 Mini: setup goes on without it.");  // the way on without a network
        NOT_SEE(s, "Accept these terms");
        s.keys("y enter");  // refused: policy was never fetched
        SEE(s, "could not be fetched");
        s.keys("esc");
        SEE(s, "You chose");
        EXPECT(!fs::exists(s.home() / "root/models/inkling-2-mini-iq3_s" / in::kPolicyFile));
    }

    const ScopedPolicySource active(
        [&](const in::CatalogEntry& e) { return e.id == "inkling-2-mini-iq3_s" ? policy : in::UsePolicy{}; });

    // Reachable policy: decline records nothing, accept records TONA-POLICY-ACCEPTED.json and starts install
    {
        Session s(amd_pc(), "tui-policy-accept");
        s.wizard().set_policy_model_source(loopback_policy_source(srv));
        s.keys("enter enter");
        // One page for all chosen models, the extra terms with their link, no policy text, no limitations
        SEE(s, "Licenses");
        SEE(s, "Inkling 2 Mini");
        SEE(s, "Apache-2.0 + Model Acceptable Use Policy");
        SEE(s, "Cohere Transcribe 2.0");
        SEE(s, "    " + url);
        SEE(s, "The weights come from the publishers. Their terms bind you directly.");
        SEE(s, "If you open Tona's API to others, pass the terms on.");
        SEE(s, "Accept these terms and install?");  // the footer answers it
        SEE(s, "Enter/y accept and install");
        NOT_SEE(s, body);
        NOT_SEE(s, "Known limitations");
        NOT_SEE(s, "changed since");
        NOT_SEE(s, "Lines ");
        s.keys("n");
        SEE(s, "You chose");
        const fs::path record = s.home() / "root/models/inkling-2-mini-iq3_s" / in::kPolicyFile;
        EXPECT(!fs::exists(record));

        s.keys("enter");
        SEE(s, url);
        s.keys("y");
        s.wizard().wait_installed();
        SEE(s, "Tona is installed");
        EXPECT(fs::exists(record));
    }
    test_headless_policy_gate(srv, body);
}

}  // namespace

int main() {
    return run("tui_policy_flows", [] {
        test_policy_prompt_and_headless_gate();
        return 0;
    });
}
