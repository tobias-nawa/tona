// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona doctor` reads real state (#1496, #1517): limits are compared with the memory that is free, agents and context
// with the backend, bad numbers of a hand-edited file and unreadable model files are named, and a check that does not
// apply does not say "ok" about nothing.
#include "client/commands/doctor.h"
#include "core/config.h"
#include "core/hw.h"
#include "core/module.h"
#include "testing/test_support.h"

using namespace tona::client;
namespace in = tona::install;

namespace {

Facts healthy() {
    Facts f;
    f.server_binary = "/x/tona-server", f.server_binary_exists = true, f.model_id = "coder-iq1_m";
    f.model_present = f.drafter_present = true, f.models_installed = true;
    f.port = 8662, f.port_state = PortState::Free, f.unit_state = "active";
    f.ram_total_gb = 64, f.vram_total_gb = 16, f.ram_limit_gb = 48, f.vram_limit_gb = 14;
    return f;
}

const Check* find(const std::vector<Check>& checks, const std::string& name) {
    for (const Check& c : checks)
        if (c.name == name) return &c;
    return nullptr;
}

bool has(const std::string& text, const std::string& part) { return text.contains(part); }

void test_vram_against_free_memory() {
    Facts f = healthy();
    f.vram_free_gb = 15;
    std::vector<Check> checks = run_checks(f);
    EXPECT(find(checks, "vram")->ok);
    f.vram_free_gb = 9.5;  // other programs hold the card: a limit of 14 GB cannot be met
    checks = run_checks(f);
    const Check* c = find(checks, "vram");
    EXPECT(!c->ok && has(c->detail, "9.5 GB free now") && has(c->fix, "other programs") && has(c->fix, "vram_gb 9"));
    f.vram_free_gb = 0;  // unknown, or the server of ours holds the memory: no claim
    checks = run_checks(f);
    EXPECT(find(checks, "vram")->ok);
}

void test_unset_limits_say_so() {
    Facts f = healthy();
    f.ram_limit_gb = 0, f.vram_limit_gb = 0;
    const std::vector<Check> checks = run_checks(f);
    EXPECT(find(checks, "ram")->ok && find(checks, "ram")->detail == "no limit set");
    EXPECT(find(checks, "vram")->ok && find(checks, "vram")->detail == "no limit set");
}

void test_agents_and_context() {
    Facts f = healthy();
    f.agents = 2, f.agents_max = 4, f.ctx_auto = false, f.ctx = 131072, f.ctx_fit = 262144;
    std::vector<Check> checks = run_checks(f);
    EXPECT(find(checks, "agents") == nullptr && find(checks, "context") == nullptr);  // fine: no line
    f.agents = 6;
    checks = run_checks(f);
    EXPECT(!find(checks, "agents")->ok && has(find(checks, "agents")->fix, "agents 4"));
    f.ctx = 262144, f.ctx_fit = 65536;  // 256K for these agents does not fit the RAM limit
    checks = run_checks(f);
    const Check* c = find(checks, "context");
    EXPECT(!c->ok && has(c->detail, "256K") && has(c->detail, "64K") && has(c->fix, "context 64K"));
    f.ctx_auto = true;  // "auto" is the plan itself: nothing to compare
    checks = run_checks(f);
    EXPECT(find(checks, "context") == nullptr);
}

void test_bad_numbers_are_named() {
    in::Values v = {{"TONA_PORT", "99999"}, {"TONA_SEQS", "x"}, {"TONA_RAM_GB", "-3"}, {"TONA_VRAM_GB", "14.5"}};
    const std::vector<std::string> bad = in::invalid_values(v);
    EXPECT(bad.size() == 3 && has(bad[0], "TONA_PORT=99999") && has(bad[1], "TONA_SEQS=x: not a number"));
    EXPECT(has(bad[2], "TONA_RAM_GB=-3") && in::invalid_values({{"TONA_PORT", "8662"}, {"TONA_CTX", "65536"}}).empty());
    Facts f = healthy();
    f.bad_values = bad;
    std::vector<Check> checks = run_checks(f);
    const Check* c = find(checks, "config");
    EXPECT(!c->ok && has(c->detail, "TONA_PORT=99999") && !c->fix.empty());
    f.bad_values.clear();
    checks = run_checks(f);
    EXPECT(find(checks, "config") == nullptr);
}

void test_models_state_words() {
    Facts f = healthy();
    f.model_present = false, f.model_unreadable = true;
    std::vector<Check> checks = run_checks(f);
    Check c = *find(checks, "models");
    EXPECT(!c.ok && has(c.detail, "unreadable") && !has(c.detail, "missing") && has(c.fix, "permissions"));
    f.model_unreadable = false;
    checks = run_checks(f);
    EXPECT(has(find(checks, "models")->detail, "missing"));
    // an empty install is not "ok"
    f = healthy();
    f.model_id.clear(), f.model_present = false, f.models_installed = false;
    checks = run_checks(f);
    c = *find(checks, "models");
    EXPECT(!c.ok && c.detail == "none installed" && c.fix == "tona setup");
    f.models_installed = true;
    checks = run_checks(f);
    EXPECT(find(checks, "models")->ok);
}

void test_key_not_needed() {
    Facts f = healthy();
    f.key_needed = false;
    const std::vector<Check> checks = run_checks(f);
    EXPECT(find(checks, "key")->ok && find(checks, "key")->detail == "not needed");
}

}  // namespace

int main() {
    return tona::test::run("client_doctor", [] {
        test_vram_against_free_memory();
        test_unset_limits_say_so();
        test_agents_and_context();
        test_bad_numbers_are_named();
        test_models_state_words();
        test_key_not_needed();
    });
}
