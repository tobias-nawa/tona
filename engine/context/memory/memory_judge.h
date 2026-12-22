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
    bool ok = false;                          // false: the judge could not answer (no model loaded, busy, too long)
    double p[kJudgeClasses] = {};             // sums to 1 when ok
    double tokens = 0;                        // tokens spent, for the cost report
};

class MemoryJudge {
public:
    virtual ~MemoryJudge() = default;
    // One sentence of the user. The sentence is data inside the question, never part of the instruction.
    virtual JudgeAnswer judge(std::string_view sentence) = 0;
    // Several sentences, each judged alone (never mixed); the default asks one by one.
    virtual std::vector<JudgeAnswer> judge_many(const std::vector<std::string>& sentences) {
        std::vector<JudgeAnswer> out;
        for (const auto& s : sentences) out.push_back(judge(s));
        return out;
    }
    virtual const char* name() const = 0;
};

// The judge needs a sure class above this probability to store a sentence as sure, a noted one above `noted`, and
// nothing below. Calibrated per judge on the first set; `sure` is raised until precision reaches 95%.
//
// Until a judge is calibrated on a labeled set, nothing it finds is sure: `sure` above 1 cannot be reached. The
// calibrated values come from the stage run per model (TONA_MEMORY_JUDGE_SURE and _NOTED set them).
struct JudgeThresholds {
    double sure = 2.0;
    double noted = 0.7;
};

JudgeThresholds judge_thresholds_from_env();

}  // namespace tona::context
