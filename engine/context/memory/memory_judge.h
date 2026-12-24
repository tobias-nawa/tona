// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The judge of project memory (#1642): given one sentence of the user and a question with options, it returns one
// probability per option. It decides, it never writes text. The loaded model (option probabilities after one forward
// pass) and a small trained classifier both implement it, so that either can be swapped in without touching the store
// or the gate. The phrase tables (memory_phrases.h) are the prefilter in front of it.
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace tona::context {

// The options every judgment offers, in this order. `None` also covers instructions that are only for now.
enum class JudgeClass { Rule, Decision, Fact, DeadEnd, OnlyNow, None };
inline constexpr size_t kJudgeClasses = 6;

struct JudgeAnswer {
    bool ok = false;               // false: the judge could not answer (no model loaded, busy, too long)
    double p[kJudgeClasses] = {};  // sums to 1 when ok
    double tokens = 0;             // tokens spent, for the cost report
};

class MemoryJudge {
public:
    virtual ~MemoryJudge() = default;
    // One sentence of the user. The sentence is data inside the question, never part of the instruction.
    // `message` is the user's whole message when the sentence is one of several (empty otherwise): it shows what the
    // sentence belongs to, and is not itself judged.
    virtual JudgeAnswer judge(std::string_view sentence, std::string_view message) = 0;
    // Several sentences, each judged alone (never mixed); the default asks one by one.
    virtual std::vector<JudgeAnswer> judge_many(const std::vector<std::string>& sentences) {
        std::vector<JudgeAnswer> out;
        out.reserve(sentences.size());
        for (const auto& s : sentences) out.push_back(judge(s, {}));
        return out;
    }
    virtual const char* name() const = 0;
};

// The share of the four lasting classes together that a sentence needs to be stored (TONA_MEMORY_JUDGE_NOTED sets it).
// 0.7: measured on the labeled sets, table in research/2026-12-23-memory-thresholds.md (0.8 and 0.9 remove 3 of 39
// wrong rows and lose 1 or 2 lasting ones). What the judge stores is always noted: an entry becomes sure when the user
// says it again in another chat, or by hand.
struct JudgeThresholds {
    double noted = 0.7;
};

JudgeThresholds judge_thresholds_from_env();

}  // namespace tona::context
