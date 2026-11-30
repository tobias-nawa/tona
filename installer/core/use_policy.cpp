#include "core/use_policy.h"

#include <chrono>
#include <ctime>
#include <fstream>
#include <sstream>

#include "core/licence.h"
#include "nlohmann/json.hpp"
#include "offer/offer.h"
#include "update/crypto.h"
#include "update/fetch.h"

namespace fs = std::filesystem;
using nlohmann::json;

namespace tona::install {

namespace {

constexpr uint64_t kMaxPolicyBytes = uint64_t{512} * 1024;  // a policy is a few pages
constexpr int kPolicySeconds = 30;

std::string now_utc() {
    const std::time_t t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

json read_record(const fs::path& file) {
    std::ifstream in(file);
    if (!in) return json::object();
    const json j = json::parse(in, nullptr, false);
    return j.is_object() ? j : json::object();
}

}  // namespace

UsePolicy use_policy_of(const CatalogEntry& e) {
    const offer::ModelCard* c = offer::model_card(e.id);
    return c ? UsePolicy{c->license.policy_name, c->license.policy_url} : UsePolicy{};
}

PolicyText fetch_policy(const ModelSource& src, const UsePolicy& p) {
    update::FetchRequest req{p.url, kMaxPolicyBytes, 0, kPolicySeconds, 0,
                             ""};  // no token: another origin than the hub
    std::string body;
    const update::FetchResult r = update::fetch_text(src.fetch, req, body);
    if (!r.ok || body.empty()) return {};
    update::Sha256 h;
    h.update(body.data(), body.size());
    const auto d = h.finish();
    return {true, printable(body), update::to_hex(d.data(), d.size())};
}

std::string accepted_hash(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir) {
    const json j = read_record(model_dir(models_dir, e) / kPolicyFile);
    if (j.value("policy_url", "") != p.url) return "";
    return j.value("policy_sha256", "");
}

PolicyCheck check_policy(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir,
                         const ModelSource& src) {
    if (p.url.empty()) return {PolicyState::NoPolicy, {}};
    const std::string before = accepted_hash(e, p, models_dir);
    PolicyCheck c;
    c.now = fetch_policy(src, p);
    if (!c.now.ok) {  // offline: the last acceptance of this policy holds; without one there is nothing to accept
        c.state = before.empty() ? PolicyState::Unreachable : PolicyState::Accepted;
        return c;
    }
    if (before.empty())
        c.state = fs::exists(model_dir(models_dir, e) / kPolicyFile) ? PolicyState::Changed : PolicyState::NotAccepted;
    else
        c.state = before == c.now.sha256 ? PolicyState::Accepted : PolicyState::Changed;
    return c;
}

std::vector<std::string> policy_notice(const UsePolicy& p, const std::vector<std::string>& limitations) {
    std::vector<std::string> lines = {
        p.name + ": " + p.url,
        "The weights come from the publisher via Hugging Face. Tona does not host them.",
        "This policy binds you directly, as the publisher's terms for the model: Tona is not a party to it.",
        "If you open Tona's API to other people, you are responsible for passing the policy on to them.",
    };
    if (!limitations.empty()) {
        lines.emplace_back("Known limitations of the model:");
        for (const std::string& l : limitations) lines.push_back("  - " + l);
    }
    return lines;
}

std::string record_acceptance(const CatalogEntry& e, const UsePolicy& p, const PolicyText& text,
                              const std::string& models_dir, const std::string& when) {
    const fs::path dir = model_dir(models_dir, e);
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) return dir.string() + ": " + ec.message();
    const json j = {{"accepted_at", when},          {"policy_name", p.name}, {"policy_url", p.url},
                    {"policy_sha256", text.sha256}, {"model", e.id},         {"repo", e.repo},
                    {"revision", e.revision}};
    std::ofstream out(dir / kPolicyFile, std::ios::binary | std::ios::trunc);
    out << j.dump(2) << "\n";
    return out ? "" : (dir / kPolicyFile).string() + ": cannot write";
}

std::string policy_gate(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir,
                        const ModelSource& src) {
    const PolicyCheck c = check_policy(e, p, models_dir, src);
    const std::string how = " Run: tona accept " + e.id;
    switch (c.state) {
        case PolicyState::NoPolicy:
        case PolicyState::Accepted:
            return "";
        case PolicyState::NotAccepted:
            return e.id + ": the use policy (" + p.url + ") has not been accepted yet." + how;
        case PolicyState::Changed:
            return e.id + ": the use policy (" + p.url + ") changed since you accepted it; read it again." + how;
        case PolicyState::Unreachable:
            return e.id + ": the use policy (" + p.url +
                   ") cannot be fetched, so it cannot be shown and accepted. "
                   "Check the connection and try again.";
    }
    return "";
}

std::string accept_policy(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir,
                          const ModelSource& src, const std::vector<std::string>& limitations, const AcceptIo& io) {
    if (p.url.empty()) return "";
    const PolicyCheck c = check_policy(e, p, models_dir, src);
    if (c.state == PolicyState::Accepted) return "";
    if (!c.now.ok)
        return e.id + ": the use policy (" + p.url + ") cannot be fetched, so it cannot be shown and accepted.";
    if (c.state == PolicyState::Changed) io.show("The policy changed since you accepted it.\n");
    std::string screen;
    for (const std::string& l : licence_lines(licence_of(e))) screen += l + "\n";
    for (const std::string& l : policy_notice(p, limitations)) screen += l + "\n";
    io.show(screen + "\n" + c.now.text + (c.now.text.ends_with('\n') ? "" : "\n") + "\n");
    if (!io.ask || !io.ask("Accept the " + p.name + " for " + e.id + "?")) return "declined: nothing is recorded";
    return record_acceptance(e, p, c.now, models_dir, now_utc());
}

}  // namespace tona::install
