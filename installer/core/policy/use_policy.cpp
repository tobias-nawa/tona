// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/policy/use_policy.h"

#include <cerrno>
#include <chrono>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>

#include "base/json_safe.h"
#include "base/sha256.h"
#include "core/release/licence.h"
#include "offer/offer.h"
#include "third_party/nlohmann/json.hpp"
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
    std::ostringstream ss;
    ss << in.rdbuf();
    const json j = tona::safe_json_parse(ss.str());
    return j.is_object() ? j : json::object();
}

std::string json_str(const json& obj, const char* key) {
    if (!obj.is_object()) return {};
    const auto it = obj.find(key);
    return it != obj.end() && it->is_string() ? it->get<std::string>() : std::string();
}

}  // namespace

namespace {

// True when the tag name ends at `pos`: a space, a slash or the closing bracket (not another letter)
bool ends_name(const std::string& s, size_t pos) {
    return pos < s.size() && std::strchr(" >/\t\r\n", s[pos]) != nullptr;
}

// Removes "<tag ...> ... </tag>" for the blocks that are page frame, not policy text
std::string drop_blocks(std::string s, const std::string& tag) {
    const auto lower = [](std::string v) {
        for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return v;
    };
    for (;;) {
        const std::string low = lower(s);
        size_t open = low.find("<" + tag);
        // "<head" must not match "<header": the name ends at a space, a slash or the closing bracket
        while (open != std::string::npos && !ends_name(low, open + tag.size() + 1))
            open = low.find("<" + tag, open + 1);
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
                   (std::isalpha(static_cast<unsigned char>(s[i + 1])) || s[i + 1] == '/' || s[i + 1] == '!')) {
            const size_t end = s.find('>', i);
            if (end == std::string::npos) break;
            i = end, out += ' ';
        } else {
            out += s[i];
        }
    }
    return out;
}

void append_utf8(std::string& out, unsigned long cp) {
    if (cp == 160 || cp < 0x20 || cp > 0x10ffff) {  // the no-break space is a plain space, controls are dropped
        out += ' ';
    } else if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += {static_cast<char>(0xc0 | (cp >> 6)), static_cast<char>(0x80 | (cp & 0x3f))};
    } else if (cp < 0x10000) {
        out += {static_cast<char>(0xe0 | (cp >> 12)), static_cast<char>(0x80 | ((cp >> 6) & 0x3f)),
                static_cast<char>(0x80 | (cp & 0x3f))};
    } else {
        out += {static_cast<char>(0xf0 | (cp >> 18)), static_cast<char>(0x80 | ((cp >> 12) & 0x3f)),
                static_cast<char>(0x80 | ((cp >> 6) & 0x3f)), static_cast<char>(0x80 | (cp & 0x3f))};
    }
}

// The code point of the numeric entity at s[i] ("&#8217;", "&#x2019;"); 0 and `end` untouched when there is none
bool numeric_entity(const std::string& s, size_t i, unsigned long& cp, size_t& end) {
    end = s.find(';', i);
    if (s[i] != '&' || i + 2 >= s.size() || s[i + 1] != '#' || end == std::string::npos || end - i > 9) return false;
    const bool hex = s[i + 2] == 'x' || s[i + 2] == 'X';
    const size_t from = i + (hex ? 3 : 2);
    const std::string digits = s.substr(from, end - from);
    if (digits.empty() || digits.find_first_not_of(hex ? "0123456789abcdefABCDEF" : "0123456789") != std::string::npos)
        return false;
    cp = std::stoul(digits, nullptr, hex ? 16 : 10);
    return true;
}

// "&#8217;" and "&#x2019;" as UTF-8
std::string decode_numeric_entities(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); i++) {
        unsigned long cp = 0;
        size_t end = 0;
        if (numeric_entity(s, i, cp, end))
            append_utf8(out, cp), i = end;
        else
            out += s[i];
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
    return decode_numeric_entities(s);
}

}  // namespace

std::string normalize_policy(const std::string& raw) {
    std::string s = raw;
    if (s.contains('<') || s.contains('&')) {
        for (const char* tag : {"head", "script", "style", "noscript", "svg", "nav", "header", "footer"})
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

std::string policy_hash(const std::string& text) { return tona::sha256_hex(normalize_policy(text)); }

namespace {
PolicySource& policy_source() {
    static PolicySource source;
    return source;
}
}  // namespace

void set_policy_source(PolicySource source) { policy_source() = std::move(source); }

UsePolicy use_policy_of(const CatalogEntry& e) {
    if (policy_source()) return policy_source()(e);
    const offer::ModelCard* c = offer::model_card(e.id);
    return c ? UsePolicy{c->license.policy_name, c->license.policy_url, c->license.policy_sha256,
                         c->license.policy_read}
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
    const json rec = read_record(model_dir(models_dir, e) / kPolicyFile);
    return json_str(rec, "policy_url") == p.url ? json_str(rec, "policy_sha256") : "";
}

namespace {

// The record of an acceptance of this policy URL; an empty object when there is none
json record_of(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir) {
    const json j = read_record(model_dir(models_dir, e) / kPolicyFile);
    return json_str(j, "policy_url") == p.url ? j : json::object();
}

// The last live hash a check stored: what an offline check compares the acceptance with
std::string believed_hash(const json& rec) { return json_str(rec, "last_seen_sha256"); }

void remember_live(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir, const std::string& hash) {
    json rec = record_of(e, p, models_dir);
    if (rec.empty() || json_str(rec, "last_seen_sha256") == hash) return;
    rec["last_seen_sha256"] = hash;
    std::ofstream(model_dir(models_dir, e) / kPolicyFile, std::ios::binary | std::ios::trunc) << rec.dump(2) << "\n";
}

}  // namespace

PolicyCheck check_policy(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir,
                         const ModelSource& src) {
    if (p.url.empty()) return {};
    const json rec = record_of(e, p, models_dir);
    const std::string accepted = json_str(rec, "policy_sha256");
    PolicyCheck c;
    c.now = fetch_policy(src, p);
    if (!c.now.ok) {  // offline: the last acceptance of this policy holds; without one there is nothing to accept
        c.state = accepted.empty() ? PolicyState::Unreachable : PolicyState::Accepted;
        return c;
    }
    remember_live(e, p, models_dir, c.now.sha256);
    c.changed_since_read = !p.sha256.empty() && c.now.sha256 != p.sha256;
    if (accepted.empty())
        c.state = fs::exists(model_dir(models_dir, e) / kPolicyFile) ? PolicyState::Changed : PolicyState::NotAccepted;
    else
        c.state = accepted == c.now.sha256 ? PolicyState::Accepted : PolicyState::Changed;
    return c;
}

std::string policy_start_gate(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir) {
    if (p.url.empty()) return "";
    const json rec = record_of(e, p, models_dir);
    const std::string accepted = json_str(rec, "policy_sha256");
    const std::string seen = believed_hash(rec);
    if (!accepted.empty() && (seen.empty() || accepted == seen)) return "";
    return e.id + ": the use policy (" + p.url + ") is not accepted in its current form. Run: tona accept " + e.id;
}

std::string start_gate(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir) {
    if (p.url.empty()) return "";
    const fs::path dir = model_dir(models_dir, e);
    std::error_code ec;
    for (const ModelFile& f : e.files) {
        if (fs::is_regular_file(dir / f.name(), ec)) continue;
        return (e.title.empty() ? e.id : e.title) + ": the model files are missing (" + dir.string() +
               "). Run tona setup, or choose another model with tona use <id>.";
    }
    return policy_start_gate(e, p, models_dir);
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
    errno = 0;
    std::ofstream out(dir / kPolicyFile, std::ios::binary | std::ios::trunc);
    out << j.dump(2) << "\n";
    out.flush();
    if (out) return "";
    const std::string why = errno != 0 ? std::string(": ") + std::strerror(errno) : "";
    return (dir / kPolicyFile).string() + ": cannot write" + why;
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
            return e.id + ": the use policy (" + p.url + ") cannot be fetched, so it cannot be shown and accepted. " +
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
    if (c.changed_since_read) io.show("The policy changed since " + p.read + ", when it was last reviewed for Tona.\n");
    std::string screen;
    for (const std::string& l : licence_lines(licence_of(e))) screen += l + "\n";
    for (const std::string& l : policy_notice(p, limitations)) screen += l + "\n";
    io.show(screen + "\n" + c.now.text + (c.now.text.ends_with('\n') ? "" : "\n") + "\n");
    if (!io.ask || !io.ask("Accept the " + p.name + " for " + e.id + "?")) return "declined: nothing is recorded";
    return record_acceptance(e, p, c.now, models_dir, now_utc());
}

}  // namespace tona::install
