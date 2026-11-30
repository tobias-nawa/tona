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

}  // namespace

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

namespace {

json read_record(const fs::path& file) {
    std::ifstream in(file);
    if (!in) return json::object();
    const json j = json::parse(in, nullptr, false);
    return j.is_object() ? j : json::object();
}

}  // namespace

namespace {

// Removes "<tag ...> ... </tag>" for the blocks that are page frame, not policy text
std::string drop_blocks(std::string s, const std::string& tag) {
    const auto lower = [](std::string v) {
        for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return v;
    };
    for (;;) {
        const std::string low = lower(s);
        const size_t open = low.find("<" + tag);
        if (open == std::string::npos) return s;
        const size_t close = low.find("</" + tag, open);
        const size_t end = close == std::string::npos ? std::string::npos : low.find('>', close);
        s.erase(open, end == std::string::npos ? std::string::npos : end + 1 - open);
    }
}

std::string drop_tags(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); i++) {
        if (s.compare(i, 4, "<!--") == 0) {
            const size_t end = s.find("-->", i);
            if (end == std::string::npos) break;
            i = end + 2, out += ' ';
        } else if (s[i] == '<' && i + 1 < s.size() &&
                   (std::isalpha(static_cast<unsigned char>(s[i + 1])) || s[i + 1] == '/')) {
            const size_t end = s.find('>', i);
            if (end == std::string::npos) break;
            i = end, out += ' ';
        } else {
            out += s[i];
        }
    }
    return out;
}

std::string decode_entities(std::string s) {
    static const std::vector<std::pair<std::string, std::string>> table = {
        {"&nbsp;", " "}, {"&lt;", "<"},   {"&gt;", ">"}, {"&quot;", "\""},
        {"&#39;", "'"},  {"&apos;", "'"}, {"&amp;", "&"}};
    for (const auto& [from, to] : table)
        for (size_t at = s.find(from); at != std::string::npos; at = s.find(from, at + to.size()))
            s.replace(at, from.size(), to);
    return s;
}

}  // namespace

std::string normalize_policy(const std::string& raw) {
    std::string s = raw;
    if (s.contains('<') || s.contains('&')) {
        for (const char* tag : {"script", "style", "noscript", "svg", "nav", "header", "footer"})
            s = drop_blocks(s, tag);
        s = decode_entities(drop_tags(s));
    }
    std::string out;
    bool space = false;
    for (const char c : s) {
        const auto u = static_cast<unsigned char>(c);
        if (u == ' ' || u == '\t' || u == '\n' || u == '\r' || u < 0x20) {
            space = !out.empty();
        } else {
            if (space) out += ' ';
            space = false, out += c;
        }
    }
    return out;
}

std::string policy_hash(const std::string& text) {
    const std::string n = normalize_policy(text);
    update::Sha256 h;
    h.update(n.data(), n.size());
    const auto d = h.finish();
    return update::to_hex(d.data(), d.size());
}

PolicyText pinned_policy(const UsePolicy& p) {
    const std::string n = normalize_policy(p.text);
    return n.empty() ? PolicyText{} : PolicyText{true, n, policy_hash(n)};
}

UsePolicy use_policy_of(const CatalogEntry& e) {
    const offer::ModelCard* c = offer::model_card(e.id);
    return c ? UsePolicy{c->license.policy_name, c->license.policy_url, c->license.policy_text, c->license.policy_read}
             : UsePolicy{};
}

PolicyText fetch_policy(const ModelSource& src, const UsePolicy& p) {
    update::FetchRequest req{p.url, kMaxPolicyBytes, 0, kPolicySeconds, 0,
                             ""};  // no token: another origin than the hub
    std::string body;
    const update::FetchResult r = update::fetch_text(src.fetch, req, body);
    const std::string n = r.ok ? normalize_policy(body) : "";
    return n.empty() ? PolicyText{} : PolicyText{true, n, policy_hash(n)};
}

std::string accepted_hash(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir) {
    return read_record(model_dir(models_dir, e) / kPolicyFile).value("policy_url", "") == p.url
               ? read_record(model_dir(models_dir, e) / kPolicyFile).value("policy_sha256", "")
               : "";
}

namespace {

// The record of an acceptance of this policy URL; an empty object when there is none
json record_of(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir) {
    const json j = read_record(model_dir(models_dir, e) / kPolicyFile);
    return j.value("policy_url", "") == p.url ? j : json::object();
}

// The last live hash a check stored; else the pinned copy: what an offline check compares the acceptance with
std::string believed_hash(const json& rec, const UsePolicy& p) {
    const std::string seen = rec.value("last_seen_sha256", "");
    return seen.empty() ? pinned_policy(p).sha256 : seen;
}

void remember_live(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir, const std::string& hash) {
    json rec = record_of(e, p, models_dir);
    if (rec.empty() || rec.value("last_seen_sha256", "") == hash) return;
    rec["last_seen_sha256"] = hash;
    std::ofstream(model_dir(models_dir, e) / kPolicyFile, std::ios::binary | std::ios::trunc) << rec.dump(2) << "\n";
}

}  // namespace

PolicyCheck check_policy(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir,
                         const ModelSource& src) {
    if (p.url.empty()) return {};
    const json rec = record_of(e, p, models_dir);
    const std::string accepted = rec.value("policy_sha256", "");
    PolicyCheck c;
    c.now = pinned_policy(p);
    const PolicyText live = fetch_policy(src, p);
    if (live.ok) remember_live(e, p, models_dir, live.sha256);
    if (live.ok && live.sha256 != c.now.sha256) c.now = live, c.live = true;  // the page moved on from the pinned copy
    const std::string want = live.ok ? live.sha256 : believed_hash(rec, p);
    if (accepted.empty())
        c.state = fs::exists(model_dir(models_dir, e) / kPolicyFile) ? PolicyState::Changed : PolicyState::NotAccepted;
    else
        c.state = accepted == want ? PolicyState::Accepted : PolicyState::Changed;
    if (!live.ok && c.state == PolicyState::Changed && accepted == c.now.sha256) c.state = PolicyState::Accepted;
    return c;
}

std::string policy_start_gate(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir) {
    if (p.url.empty()) return "";
    const json rec = record_of(e, p, models_dir);
    const std::string accepted = rec.value("policy_sha256", "");
    if (!accepted.empty() && accepted == believed_hash(rec, p)) return "";
    return e.id + ": the use policy (" + p.url + ") is not accepted in its current form. Run: tona accept " + e.id;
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
    const json j = {{"accepted_at", when},
                    {"policy_name", p.name},
                    {"policy_url", p.url},
                    {"policy_sha256", text.sha256},
                    {"last_seen_sha256", text.sha256},
                    {"model", e.id},
                    {"repo", e.repo},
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
    }
    return "";
}

std::string accept_policy(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir,
                          const ModelSource& src, const std::vector<std::string>& limitations, const AcceptIo& io) {
    if (p.url.empty()) return "";
    const PolicyCheck c = check_policy(e, p, models_dir, src);
    if (c.state == PolicyState::Accepted) return "";
    if (!c.now.ok)  // no pinned copy in the offer data and the page does not answer
        return e.id + ": the use policy (" + p.url + ") cannot be fetched, so it cannot be shown and accepted.";
    if (c.state == PolicyState::Changed) io.show("The policy changed since you accepted it.\n");
    if (c.live) io.show("The publisher's page differs from the copy Tona ships; this is the live text.\n");
    std::string screen;
    for (const std::string& l : licence_lines(licence_of(e))) screen += l + "\n";
    for (const std::string& l : policy_notice(p, limitations)) screen += l + "\n";
    if (!c.live && !p.read.empty()) screen += "Tona's copy of the text, read on " + p.read + ".\n";
    io.show(screen + "\n" + c.now.text + (c.now.text.ends_with('\n') ? "" : "\n") + "\n");
    if (!io.ask || !io.ask("Accept the " + p.name + " for " + e.id + "?")) return "declined: nothing is recorded";
    return record_acceptance(e, p, c.now, models_dir, now_utc());
}

}  // namespace tona::install
