// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/job.h"

#include <algorithm>
#include <cstdio>
#include <format>

#include "base/io/httplib_include.h"
#include "base/utf8_sanitize.h"

namespace tona::server {

// How the conversation was found: ", conversation from RAM in 12 ms, checkpoint at 4096, slot 1"
std::string describe_slot(const Job& j, int seqs, int slot) {
    // The time of saving the displaced conversation is its own value; a file copied into the slot is no RAM figure.
    // A backend that computes a restored conversation again (the CPU reference) names the time as what it is
    std::string s =
        j.info.slot > 0 && j.info.replayed  ? std::format(", conversation replayed in {:.0f} ms", j.info.swap_ms)
        : j.info.slot > 0 && !j.info.mapped ? std::format(", conversation from RAM in {:.0f} ms", j.info.swap_ms)
        : j.info.slot < 0                   ? std::format(", new conversation (stashing {:.0f} ms)", j.info.swap_ms)
                                            : std::string();
    if (j.info.keep_ms >= 1) s += std::format(", displaced conversation saved in {:.0f} ms", j.info.keep_ms);
    if (j.info.ckpt)
        s += std::format(", checkpoint at {}{}", j.info.ckpt, j.info.tail ? " (before the fixed end)" : "");
    if (j.info.disk_ms > 0) {
        const double copy = j.info.mapped && !j.info.replayed ? j.info.swap_ms : 0.0;  // the rows' copy from the file
        s += std::format(", from the SSD in {:.0f} ms", j.info.disk_ms + copy);
    }
    if (seqs > 1) s += std::format(", slot {}", slot);
    return s;
}

namespace {

// System prompt text of a request body, from the system field and mid-history system messages
std::string system_text(const json& body) {
    std::string sys;
    auto add = [&](const json& c) {
        if (c.is_string())
            sys += c.get<std::string>();
        else if (c.is_array())
            for (const auto& b : c)
                if (b.is_object() && b.contains("text") && b["text"].is_string()) sys += b["text"].get<std::string>();
    };
    if (body.contains("system")) add(body["system"]);
    if (body.contains("messages") && body["messages"].is_array())
        for (const auto& m : body["messages"])
            if (m.is_object() && m.value("role", "") == "system" && m.contains("content")) add(m["content"]);
    return sys;
}

// Name of the last path component after "Primary working directory: ", empty if absent
std::string project_from_system(const std::string& sys) {
    const std::string key = "Primary working directory: ";
    const size_t p = sys.find(key);
    if (p == std::string::npos) return "";
    std::string dir = sys.substr(p + key.size(), sys.find('\n', p) - p - key.size());
    while (!dir.empty() && (dir.back() == '/' || dir.back() == ' ' || dir.back() == '\r')) dir.pop_back();
    return dir.substr(dir.find_last_of('/') + 1);
}

}  // namespace

std::deque<std::shared_ptr<Job>>::iterator next_job(std::deque<std::shared_ptr<Job>>& q, bool busy) {
    auto it = std::min_element(q.begin(), q.end(), [](const auto& a, const auto& b) { return a->prio() < b->prio(); });
    return it != q.end() && ((*it)->warm || (*it)->idle) && busy ? q.end() : it;
}

std::deque<std::shared_ptr<Job>>::iterator next_slice_job(std::deque<std::shared_ptr<Job>>& q, int prefilling_prio,
                                                          int best_act_prio,
                                                          const std::function<bool(const Job&)>& short_enough) {
    auto best = q.end();
    for (auto it = q.begin(); it != q.end(); ++it) {
        const Job& c = **it;
        // A job with images waits for a prefill of its own: its encode lends the arena that the prefill in progress
        // holds as its pool, and the rows of the images belong to one prefill at a time
        if (c.warm || c.idle || !c.spans.empty()) continue;
        const bool outranks = c.prio() < prefilling_prio && c.prio() < best_act_prio;
        if (!c.cancel && !outranks && !short_enough(c)) continue;
        if (best == q.end() || c.prio() < (*best)->prio()) best = it;
    }
    return best;
}

std::string first_header(const httplib::Request& req, const char* primary, const char* fallback) {
    std::string v = req.get_header_value(primary);
    return !v.empty() ? v : req.get_header_value(fallback);
}

std::string extract_session_header(const httplib::Request& req) {
    return first_header(req, "x-tona-session", "x-claude-code-session-id");
}

std::string extract_agent_header(const httplib::Request& req) {
    return first_header(req, "x-tona-agent", "x-claude-code-agent-id");
}

std::string log_label(std::string_view text) {
    constexpr size_t kMaxLabelBytes = 128;  // a directory name or an id; the log row must stay one short line
    std::string out;
    for (const char c : sanitize_utf8(text)) {
        const auto u = static_cast<unsigned char>(c);
        if (u == '[' || u == ']')
            out += '_';
        else if (u >= 0x20 && u != 0x7f)
            out += c;
    }
    size_t n = std::min(out.size(), kMaxLabelBytes);
    while (n > 0 && n < out.size() && (static_cast<unsigned char>(out[n]) & 0xC0) == 0x80)
        n--;  // not inside a character
    out.resize(n);
    return out;
}

namespace {

// " [project, role]" of the engine's Request rows, empty for an unnamed main request
std::string who_of(const Job& j) {
    std::string who = j.project;
    if (j.role != "main") who += (who.empty() ? "" : ", ") + j.role;
    return who.empty() ? "" : " [" + who + "]";
}

}  // namespace

std::string refused_row(const Job& j, size_t prompt_tokens, int64_t max_ctx) {
    return std::format("Request{}: refused, {} prompt tokens, {} maximum", who_of(j), prompt_tokens, max_ctx);
}

std::string stopped_row(const Job& j, size_t done) {
    return std::format("Request{}: stopped after {} of {} prompt tokens: the client left", who_of(j),
                       std::min(done, j.prompt.size()), j.prompt.size());
}

// The chats a request belongs to (their hashes only) and whether the cache may keep it: tona_store, default true
ChatMark chat_mark_of(const httplib::Request& req, const json& body) {
    ChatMark m;
    for (const std::string& name : {extract_session_header(req), req.get_header_value("x-tona-chat")})
        if (!name.empty()) merge_tags(m.tags, {chat_tag(name)});
    const auto it = body.is_object() ? body.find("tona_store") : body.end();
    if (it != body.end() && !it->is_boolean()) throw std::invalid_argument("tona_store must be true or false");
    const std::string hdr = req.get_header_value("x-tona-store");
    m.nostore = (it != body.end() && !it->get<bool>()) || hdr == "0" || hdr == "false";
    return m;
}

void tag_origin(Job& j, const httplib::Request& req, const json& body) {
    j.mark = chat_mark_of(req, body);
    j.session = log_label(extract_session_header(req));
    j.agent = log_label(extract_agent_header(req));
    const std::string cls = first_header(req, "x-tona-role", "x-claude-code-request-class");
    j.role = cls == "main" || cls == "auxiliary" || cls == "subagent" ? cls : !j.agent.empty() ? "subagent" : "main";
    j.project = log_label(req.get_header_value("x-tona-project"));
    if (!j.project.empty()) return;
    j.project = log_label(project_from_system(system_text(body)));
}

}  // namespace tona::server
