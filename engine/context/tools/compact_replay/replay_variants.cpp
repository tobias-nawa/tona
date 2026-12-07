// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/tools/compact_replay/replay_variants.h"

#include <algorithm>

#include "context/section.h"

namespace tona::replay {

namespace {

constexpr const char* kHarnessSystem =
    "You are a context summarization agent. You get the conversation so far of a coding agent session, with the "
    "previous summary if there is one. Write a summary another agent can continue from, with these headings: "
    "Objective, Requirements, Decisions, Work State, Next Move, Relevant Files (at most 15), Important Context. Keep "
    "exact file paths, symbols, commands and error messages. Do not call tools.";

}  // namespace

size_t HarnessSim::tokens_of(const std::vector<Message>& hist, size_t from, size_t to) const {
    size_t n = 0;
    for (size_t i = from; i < to && i < hist.size(); i++) n += context::message_tokens(hist[i], count_);
    return n;
}

std::vector<Message> HarnessSim::current(const std::vector<Message>& hist) const {
    if (cut_ == 0) return hist;
    std::vector<Message> out;
    for (const auto& m : hist) {
        if (m.role != "system") break;
        out.push_back(m);
    }
    out.push_back({"user", "[Summary of the conversation so far]\n" + summary_, "", {}});
    if (cut_ < hist.size() && hist[cut_].role == "user") {
        out.push_back({"assistant", "Understood. I continue from this summary.", "", {}});
    }
    out.insert(out.end(), hist.begin() + static_cast<ptrdiff_t>(cut_), hist.end());
    return out;
}

bool HarnessSim::step(const std::vector<Message>& hist) {
    const size_t used = cfg_.overhead + (cut_ > 0 ? count_(summary_) : 0) + tokens_of(hist, cut_, hist.size());
    if (static_cast<double>(used) <= cfg_.trigger * static_cast<double>(cfg_.n_ctx)) return false;
    size_t tail = hist.size();
    size_t acc = 0;
    while (tail > cut_ + 1 && acc < cfg_.keep_tail) acc += context::message_tokens(hist[--tail], count_);
    tail = context::align_tail_cut(hist, tail, cut_ + 1);
    if (tail <= cut_ + 1 || tail >= hist.size()) return false;
    std::string body = cut_ > 0 ? "<prior-summary>\n" + summary_ + "\n</prior-summary>\n" : "";
    for (size_t i = cut_; i < tail; i++) body += context::transcript(hist[i], 2000);
    if (body.size() > 360000) body = context::clip_middle(body, 180000, 180000);
    const std::string prompt =
        "<conversation>\n" + body +
        "\n</conversation>\n\nWrite ONLY the structured summary of the conversation above using the required headings "
        "(Objective, Requirements, Decisions, Work State, Next Move, Relevant Files, Important Context). Do NOT "
        "continue the conversation or call tools.";
    ev_ = VariantEvent{};
    if (model_) {
        summary_ = model_->chat({{"system", kHarnessSystem, "", {}}, {"user", prompt, "", {}}}, cfg_.summary_tokens,
                                ev_.stall_s);
    } else {
        summary_ = context::clip(body, 8000);
    }
    cut_ = tail;
    ev_.msgs = current(hist);
    ev_.tokens = cfg_.overhead + count_(summary_) + tokens_of(hist, cut_, hist.size());
    return true;
}

std::vector<Message> mask_observations(const std::vector<Message>& hist, size_t keep_results, size_t budget_tokens,
                                       const context::TokenCounter& count) {
    std::vector<Message> out = hist;
    size_t total = 0;
    for (const auto& m : out) total += context::message_tokens(m, count);
    std::vector<size_t> results;
    for (size_t i = 0; i < out.size(); i++) {
        if (out[i].role == "tool") results.push_back(i);
    }
    const size_t protect = std::min(keep_results, results.size());
    for (size_t k = 0; k + protect < results.size() && total > budget_tokens; k++) {
        Message& m = out[results[k]];
        total -= count(m.content);
        m.content = "[output omitted]";
        total += count(m.content);
    }
    return out;
}

}  // namespace tona::replay
