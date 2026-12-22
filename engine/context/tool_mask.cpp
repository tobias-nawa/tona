// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/tool_mask.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

#include "context/tool_digest.h"

namespace tona::context {

namespace {

// Tool names differ per agent (Claude Code Read/Edit/Write, pi read/edit/write); compare in lower case.
bool is_write_tool(const std::string& name) {
    const std::string n = to_lower(name);
    return n == "edit" || n == "write" || n == "multiedit" || n == "notebookedit" || n == "apply_patch" ||
           n == "str_replace_editor" || n == "str_replace_based_edit_tool" || n == "write_file" || n == "edit_file";
}

bool is_read_tool(const std::string& name) {
    const std::string n = to_lower(name);
    return n == "read" || n == "read_file" || n == "view" || n == "cat" || n == "open_file";
}

// A read without a range shows the whole file and so replaces every earlier read of it.
bool is_full_read(const ToolCall& c) {
    if (!c.args.is_object()) return true;
    for (const char* k : {"offset", "limit", "start_line", "end_line", "line", "range", "view_range"}) {
        if (c.args.contains(k) && !c.args[k].is_null()) return false;
    }
    return true;
}

}  // namespace

const ToolCall* find_call(const std::vector<Message>& msgs, size_t tool_idx) {
    const std::string& call_id = msgs[tool_idx].call_id;
    for (size_t i = tool_idx; i-- > 0;) {
        if (msgs[i].role == "user") break;
        if (msgs[i].role != "assistant" || msgs[i].calls.empty()) continue;
        if (!call_id.empty()) {
            for (const auto& c : msgs[i].calls) {
                if (c.id == call_id) return &c;
            }
        }
        if (msgs[i].calls.size() == 1) return &msgs[i].calls.front();
    }
    return nullptr;
}

namespace {

struct Access {
    size_t idx = 0;  // index of the tool message
    std::string path;
    bool write = false;
    bool full_read = false;
    bool read = false;
};

std::vector<Access> collect_accesses(const std::vector<Message>& msgs, size_t from) {
    std::vector<Access> out;
    for (size_t i = from; i < msgs.size(); i++) {
        if (msgs[i].role != "tool") continue;
        const ToolCall* c = find_call(msgs, i);
        if (!c) continue;
        const auto paths = call_paths(*c);
        if (paths.empty()) continue;
        Access a;
        a.idx = i;
        a.path = paths.front();
        a.write = is_write_tool(c->name);
        a.read = is_read_tool(c->name);
        a.full_read = a.read && is_full_read(*c);
        if (a.write || a.read) out.push_back(std::move(a));
    }
    return out;
}

struct Candidate {
    size_t idx = 0;
    int rank = kMaskOther;
};

// Index of the first tool message of the last call group: the outputs the model has not answered yet.
size_t last_call_start(const std::vector<Message>& msgs) {
    size_t i = msgs.size();
    while (i > 0 && msgs[i - 1].role == "tool") i--;
    return i;
}

size_t loop_start(const std::vector<Message>& msgs) {
    size_t i = msgs.size();
    while (i > 0 && !(msgs[i - 1].role == "user" && !msgs[i - 1].content.empty())) i--;
    return i;
}

// Last write and last full read of each path: older reads of the path are stale.
struct Staleness {
    std::unordered_map<std::string, size_t> last_write;
    std::unordered_map<std::string, size_t> last_full;

    explicit Staleness(const std::vector<Access>& acc) {
        for (const auto& a : acc) {
            if (a.write) last_write[a.path] = a.idx;
            if (a.full_read) last_full[a.path] = a.idx;
        }
    }
    static bool later(const std::unordered_map<std::string, size_t>& m, const std::string& p, size_t i) {
        const auto it = m.find(p);
        return it != m.end() && it->second > i;
    }
    bool stale(const std::string& p, size_t i) const { return later(last_write, p, i) || later(last_full, p, i); }
};

struct PlanInput {
    const MaskView& v;
    const ShapeState& st;
    size_t last_call = 0;
    size_t loop = 0;
};

int rank_of(const PlanInput& in, const Staleness& stale, const Access* acc, size_t i, bool kept) {
    const std::vector<Message>& m = *in.v.orig;
    if (in.st.pinned.contains((*in.v.hashes)[i])) return kMaskPinned;
    if (i >= in.loop && looks_like_error(m[i].content)) return kMaskError;
    if (kept) return kMaskKept;
    if (acc == nullptr || !acc->read) return kMaskOther;
    return stale.stale(acc->path, i) ? kMaskStale : kMaskCurrent;
}

std::vector<Candidate> plan(const MaskView& v, const ShapeState& st, const MaskLimits& lim) {
    const std::vector<Message>& m = *v.orig;
    const auto acc = collect_accesses(m, v.orig_from);
    const Staleness stale(acc);
    std::unordered_map<size_t, const Access*> by_idx;
    for (const auto& a : acc) by_idx[a.idx] = &a;
    const PlanInput in{v, st, last_call_start(m), loop_start(m)};
    std::vector<size_t> tools;
    for (size_t i = v.orig_from; i < m.size(); i++) {
        if (m[i].role == "tool") tools.push_back(i);
    }
    const size_t kept_from = tools.size() > lim.keep_recent ? tools.size() - lim.keep_recent : 0;
    std::vector<Candidate> out;
    for (size_t k = 0; k < tools.size(); k++) {
        const size_t i = tools[k];
        if (i >= in.last_call || m[i].content.size() <= lim.min_chars || st.masked.contains((*v.hashes)[i])) continue;
        const auto it = by_idx.find(i);
        out.push_back({i, rank_of(in, stale, it == by_idx.end() ? nullptr : it->second, i, k >= kept_from)});
    }
    std::stable_sort(out.begin(), out.end(), [&lim](const Candidate& a, const Candidate& b) {
        return a.rank != b.rank ? a.rank < b.rank : (lim.newest_first && a.idx > b.idx);
    });
    return out;
}

std::string placeholder(const std::vector<Message>& msgs, size_t idx) {
    const std::string hint = restore_hint(find_call(msgs, idx));
    return compress_tool_output(tool_label_for(msgs, idx), msgs[idx].content) +
           (hint.empty() ? "" : "\n[Removed to save context. " + hint + "]");
}

}  // namespace

// Says how to get the content back: the same tool with the path (or the arguments) of the call that produced it.
std::string restore_hint(const ToolCall* c) {
    if (!c || c->name.empty()) return "";
    if (c->args.is_object()) {
        for (const char* k : {"file_path", "path", "filePath", "filename", "file", "notebook_path"}) {
            if (c->args.contains(k) && c->args[k].is_string()) {
                return "To get it back, call " + c->name + " again with " + k + " " + c->args[k].get<std::string>() +
                       ".";
            }
        }
    }
    return "To get it back, call " + c->name + " again with " +
           clip(c->args.dump(-1, ' ', false, json::error_handler_t::replace), 160) + ".";
}

std::string tool_label_for(const std::vector<Message>& msgs, size_t tool_idx) {
    const ToolCall* c = find_call(msgs, tool_idx);
    if (!c) return "tool";
    const auto paths = call_paths(*c);
    if (!paths.empty()) return c->name + "(" + paths.front() + ")";
    return c->name.empty() ? "tool" : c->name;
}

size_t apply_masks(const MaskView& v, const ShapeState& st, size_t& sent_tokens) {
    if (st.masked.empty()) return 0;
    size_t applied = 0;
    for (size_t i = v.orig_from; i < v.orig->size(); i++) {
        const auto it = st.masked.find((*v.hashes)[i]);
        if (it == st.masked.end() || (*v.orig)[i].role != "tool") continue;
        Message& dst = (*v.sent)[v.sent_pos(i)];
        dst.content = placeholder(*v.orig, i);
        const size_t before = (*v.tokens)[i];
        sent_tokens = sent_tokens - std::min(sent_tokens, before) + it->second;
        applied++;
    }
    return applied;
}

size_t mask_batch(const MaskView& v, ShapeState& st, size_t& sent_tokens, const MaskLimits& lim,
                  const TokenCounter& count) {
    size_t added = 0;
    for (const Candidate& c : plan(v, st, lim)) {
        if (sent_tokens <= lim.target) break;
        if (c.rank > lim.max_rank) break;
        Message masked = (*v.orig)[c.idx];
        masked.content = placeholder(*v.orig, c.idx);
        const size_t after = message_tokens(masked, count);
        const size_t before = (*v.tokens)[c.idx];
        if (after >= before) continue;
        (*v.sent)[v.sent_pos(c.idx)].content = masked.content;
        st.masked[(*v.hashes)[c.idx]] = after;
        st.masked_total++;
        if (const ToolCall* call = find_call(*v.orig, c.idx); call && is_read_tool(call->name)) {
            if (const auto paths = call_paths(*call); !paths.empty()) st.masked_at[paths.front()] = v.orig->size();
        }
        sent_tokens -= std::min(sent_tokens, before - after);
        added++;
    }
    if (added > 0) st.batches++;
    return added;
}

size_t first_change(const MaskView& v, const ShapeState& st, const MaskLimits& lim) {
    size_t first = 0;
    for (const Candidate& c : plan(v, st, lim)) {
        if (c.rank > kMaskCurrent) continue;
        if (first == 0 || v.sent_pos(c.idx) < first) first = v.sent_pos(c.idx);
    }
    return first;
}

void note_rereads(const MaskView& v, ShapeState& st) {
    if (st.masked_at.empty()) return;
    for (const auto& a : collect_accesses(*v.orig, v.orig_from)) {
        if (!a.read) continue;
        const auto it = st.masked_at.find(a.path);
        const uint64_t h = (*v.hashes)[a.idx];
        if (it == st.masked_at.end() || a.idx < it->second || st.pinned.contains(h)) continue;
        st.pinned.insert(h);
        st.rereads++;
    }
}

void prune_masks(ShapeState& st, const std::vector<uint64_t>& hashes) {
    if (st.masked.empty()) return;
    const std::unordered_set<uint64_t> live(hashes.begin(), hashes.end());
    std::erase_if(st.masked, [&](const auto& kv) { return !live.contains(kv.first); });
}

}  // namespace tona::context
