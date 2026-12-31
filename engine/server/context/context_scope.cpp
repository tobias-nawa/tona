// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Who owns a Lookback session and which session a request belongs to (#767, #772, #1637): tenant hash, API-key hash
// and session key from HTTP headers and the request body of the OpenAI and Anthropic routes.
#include <algorithm>
#include <cctype>

#include "base/io/httplib_include.h"
#include "base/project_key.h"
#include "base/sha256.h"
#include "context/chat_tag.h"
#include "context/memory/memory_filters.h"
#include "server/context/context_hook.h"
#include "server/routes/http_util.h"

namespace tona::server {

namespace {

std::string trim_ascii(std::string_view s) {
    size_t first = 0;
    while (first < s.size() && std::isspace(static_cast<unsigned char>(s[first])) != 0) first++;
    size_t last = s.size();
    while (last > first && std::isspace(static_cast<unsigned char>(s[last - 1])) != 0) last--;
    return std::string(s.substr(first, last - first));
}

std::string extract_auth_credential(const httplib::Request& req) {
    std::string tok = trim_ascii(req.get_header_value("x-api-key"));
    if (!tok.empty()) return tok;
    const std::string auth = trim_ascii(req.get_header_value("Authorization"));
    constexpr std::string_view kBearer = "bearer ";
    if (auth.size() <= kBearer.size()) return {};
    for (size_t i = 0; i < kBearer.size(); i++) {
        if (std::tolower(static_cast<unsigned char>(auth[i])) != kBearer[i]) return {};
    }
    return trim_ascii(std::string_view(auth).substr(kBearer.size()));
}

std::string extract_user_id(const json& body, bool openai_format) {
    if (!body.is_object()) return {};
    if (openai_format) {
        if (body.contains("user") && body["user"].is_string()) return trim_ascii(body["user"].get<std::string>());
        return {};
    }
    if (body.contains("metadata") && body["metadata"].is_object()) {
        const json& meta = body["metadata"];
        if (meta.contains("user_id") && meta["user_id"].is_string()) {
            return trim_ascii(meta["user_id"].get<std::string>());
        }
    }
    return {};
}

// Claude Code sends metadata.user_id as a JSON object with a device, an account and a session ID. That is the agent's
// own bookkeeping, not a user label an operator chose: counting it into the tenant made every conversation (and the
// ledger endpoint, which cannot know it) a tenant of its own. The tenant is the API credential plus a user label only
// when the label is a plain string (OpenAI `user`, a plain `metadata.user_id`); the session ID becomes the session
// key. Two users on one server need two API keys, as before.
struct UserIdentity {
    std::string user;     // plain user label, or empty
    std::string session;  // per conversation
};

std::string json_string(const json& o, const char* key) {
    return o.contains(key) && o[key].is_string() ? o[key].get<std::string>() : std::string{};
}

UserIdentity split_user_id(const std::string& raw) {
    if (raw.empty() || raw.front() != '{') return {raw, {}};
    const json doc = json::parse(raw, nullptr, false);
    if (!doc.is_object()) return {raw, {}};
    const std::string session = json_string(doc, "session_id");
    if (session.empty() && !doc.contains("device_id") && !doc.contains("account_uuid")) return {raw, {}};
    return {{}, session};
}

// Non-reversible domain-separated SHA-256 tenant hash (0 only when both the credential and the label are empty)
uint64_t hash_tenant_identity(std::string_view api_token, std::string_view user) {
    if (api_token.empty() && user.empty()) return 0;
    tona::Sha256 sha;
    constexpr std::string_view kDomain = "tona-lookback-tenant-v1";
    sha.update(kDomain.data(), kDomain.size());
    for (const std::string_view part : {api_token, user}) {
        const uint64_t len = part.size();
        sha.update(&len, sizeof(len));
        if (!part.empty()) sha.update(part.data(), part.size());
    }
    const tona::Sha256Digest d = sha.finish();
    uint64_t out = 0;
    for (size_t i = 0; i < 8; i++) out |= static_cast<uint64_t>(d[i]) << (i * 8);
    return out != 0 ? out : 1;
}

std::string explicit_session_key(const httplib::Request& req, const json& body, bool openai_format) {
    std::string session = trim_ascii(extract_session_header(req));
    if (session.empty() && openai_format && body.is_object() && body.contains("prompt_cache_key") &&
        body["prompt_cache_key"].is_string()) {
        session = trim_ascii(body["prompt_cache_key"].get<std::string>());
    }
    return session;
}

}  // namespace

uint64_t tenant_hash_for_request(const httplib::Request& req, std::string_view user_id) {
    return hash_tenant_identity(extract_auth_credential(req), split_user_id(trim_ascii(user_id)).user);
}

namespace {

// The longest chat id that is hashed into a tag; the same bound as the id of the delete route
constexpr size_t kMaxChatTagBytes = 128;

// X-Tona-Compact: a plain number of tokens; anything else is ignored
size_t compact_header(const httplib::Request& req) {
    const std::string v = trim_ascii(req.get_header_value("X-Tona-Compact"));
    if (v.empty() || v.size() > 9 || v.find_first_not_of("0123456789") != std::string::npos) return 0;
    return static_cast<size_t>(std::stoull(v));
}

// A header value written with %XX escapes (a path can hold any byte); a broken escape is kept as it is
std::string percent_decoded(std::string_view s) {
    std::string out;
    for (size_t i = 0; i < s.size(); i++) {
        const auto hex = [](char c) { return std::isxdigit(static_cast<unsigned char>(c)) != 0; };
        if (s[i] == '%' && i + 2 < s.size() && hex(s[i + 1]) && hex(s[i + 2])) {
            out.push_back(static_cast<char>(std::stoi(std::string(s.substr(i + 1, 2)), nullptr, 16)));
            i += 2;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

// The project of the launcher. What a header says is untrusted: the key must be 16 hex digits, the name and the path
// lose control and hidden characters and are cut at a character boundary. The server never opens the path.
void read_project_headers(const httplib::Request& req, context::SessionScope& scope) {
    const std::string key = trim_ascii(req.get_header_value("X-Tona-Project-Key"));
    if (!tona::base::valid_project_key(key)) return;
    scope.project_key = key;
    scope.project_path =
        context::clean_label(percent_decoded(req.get_header_value("X-Tona-Project-Path")), context::kMemoryMaxPath);
    scope.project_name =
        context::clean_label(percent_decoded(req.get_header_value("X-Tona-Project")), context::kMemoryMaxName);
}

}  // namespace

context::SessionScope session_scope_from_request(const httplib::Request& req, const json& body, bool openai_format) {
    context::SessionScope scope;
    scope.client_compact = compact_header(req);
    read_project_headers(req, scope);
    const std::string token = extract_auth_credential(req);
    const UserIdentity who = split_user_id(extract_user_id(body, openai_format));
    scope.tenant_hash = hash_tenant_identity(token, who.user);

    std::string session = explicit_session_key(req, body, openai_format);
    // The chat's own id marks what is stored for it, also when the client sends no session key (a local chat)
    const std::string chat = trim_ascii(req.get_header_value("X-Tona-Chat"));
    scope.chat_tag = context::chat_tag_of(chat.empty() ? session : chat.substr(0, kMaxChatTagBytes));
    const std::string agent = trim_ascii(extract_agent_header(req));
    const std::string cls = trim_ascii(req.get_header_value("x-claude-code-request-class"));
    if (session.empty() && !who.session.empty()) {
        // Claude Code without the gateway hint headers: its own session ID keeps one session across /compact. Helper
        // requests (titles, suggestions) share it, so they get a key of their own and never replace the main history.
        session = "cc:" + who.session + (cls == "auxiliary" ? ":aux" : "");
    }
    if (!session.empty() && !agent.empty()) {
        scope.session_key = session + ":agent=" + agent;
    } else if (!session.empty()) {
        scope.session_key = std::move(session);
    } else if (!agent.empty()) {
        scope.session_key = "agent=" + agent;
    }
    return scope;
}

ContextHook::Forgotten ContextHook::forget_session(std::optional<uint64_t> tenant, const std::string& session) {
    Forgotten out;
    const uint64_t tag = context::chat_tag_of(session);
    if (tag == 0) return out;
    out.lookback = store_.forget_chat(tenant, tag);
    const context::ChatForgot notes = memory_.forget_chat(tenant, context::chat_tag_hex(tag));
    out.memory = notes.removed;
    out.memory_kept = notes.kept;
    return out;
}

ContextHook::Forgotten ContextHook::forget_all(std::optional<uint64_t> tenant) {
    Forgotten out;
    out.lookback = store_.forget_tenant(tenant);
    const context::ChatForgot notes = memory_.forget_chat(tenant, "");
    out.memory = notes.removed;
    out.memory_kept = notes.kept;
    return out;
}

}  // namespace tona::server
