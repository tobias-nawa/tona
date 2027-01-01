// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/routes/request_options.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <map>
#include <memory>

#include "base/answer_room.h"
#include "base/env.h"

namespace tona::server {

namespace {

// Parses "key=value,key=value" from an environment variable; value_of turns the text after "=" into T and returns
// false if it cannot (the entry is then ignored with a warning)
template <class T, class F>
std::map<std::string, T> parse_pairs(const char* env_name, F value_of) {
    std::map<std::string, T> t;
    if (const char* e = tona::env::text(env_name))
        for (std::string s = e; !s.empty();) {
            const size_t c = s.find(','), q = s.find('=');
            const std::string kv = s.substr(0, c);
            T v{};
            if (q < kv.size() && value_of(kv.substr(q + 1), v))
                t[kv.substr(0, q)] = v;
            else
                fprintf(stderr, "%s: ignoring entry \"%s\"\n", env_name, kv.c_str());
            s = c == std::string::npos ? "" : s.substr(c + 1);
        }
    return t;
}

// Thinking budget per effort level: TONA_THINK_BUDGET="low=2048,medium=8192,..." (-1 or missing: unlimited)
int think_budget_of(const std::string& effort) {
    static const std::map<std::string, int> table =
        parse_pairs<int>("TONA_THINK_BUDGET", [](const std::string& text, int& out) {
            const auto r = std::from_chars(text.data(), text.data() + text.size(), out);
            return r.ec == std::errc() && r.ptr == text.data() + text.size();
        });
    const auto it = table.find(effort);
    return it == table.end() ? -1 : it->second;
}

// Sampling of the request. Without an explicit temperature (or TONA_TEMPERATURE), each model family's ChatFormat
// supplies its own default_sampling(thinking); explicit request top_p and top_k still apply.
Sampling sampling_of(const Request& q, const ChatFormat* chat) {
    static const double t_env = tona::env::number("TONA_TEMPERATURE", NAN);  // NaN: unset
    Sampling s;
    s.top_p = q.top_p > 0 && q.top_p <= 1 ? q.top_p : 1;
    s.top_k = std::max(0, q.top_k);
    s.seed = q.seed;
    s.min_p = q.min_p, s.presence_penalty = q.presence_penalty, s.frequency_penalty = q.frequency_penalty;
    s.repetition_penalty = q.repetition_penalty;
    s.logprobs = q.logprobs;
    if (!q.logit_bias.empty())
        s.logit_bias = std::make_shared<const std::vector<std::pair<int32_t, float>>>(q.logit_bias);
    if (q.temperature >= 0) {
        s.temperature = q.temperature;
    } else if (!std::isnan(t_env)) {
        s.temperature = (float)t_env;
    } else {
        const DefaultSampling d =
            chat ? chat->default_sampling(q.thinking)
                 : (q.thinking ? DefaultSampling{0.8f, 0.95f, 40} : DefaultSampling{0.7f, 0.9f, 40});
        s.temperature = d.temperature;
        if (s.top_p >= 1) s.top_p = d.top_p;
        if (s.top_k == 0) s.top_k = d.top_k;
    }
    return s;
}

}  // namespace

std::string role_effort(const std::string& role, const std::string& effort) {
    static const std::map<std::string, std::string> table =
        parse_pairs<std::string>("TONA_ROLE_EFFORT", [](const std::string& text, std::string& out) {
            out = effort_level(text);
            return true;
        });
    const auto it = table.find(role);
    return it == table.end() ? effort : it->second;
}

void configure_job(Job& job, const Request& q, const ChatFormat* chat) {
    job.max_tokens = q.max_tokens;
    if (q.warm) job.warm = true, job.role = "warm";
    job.smp = sampling_of(q, chat);
    // The text mark (watermark/mark.h) rides on sampling: greedy output has no draw to carry it. There is no switch for
    // it in the request, the code and tool call exemptions are inside the sampler (research/88-text-watermark.md).
    job.smp.mark = job.smp.temperature > 0, job.smp.start_in_think = q.thinking;
    job.smp.schema = q.response_schema;
    job.smp.schema_prefill = q.prefill;
    job.thinking = q.thinking, job.effort = q.effort;
    job.smp.think_budget = !q.thinking ? -1 : q.think_budget >= 0 ? q.think_budget : think_budget_of(q.effort);
    job.stops = q.stops;
}

void cap_think_budget(Job& job, int max_tokens, bool model_opens_think) {
    const bool reserve = tona::env::integer("TONA_THINK_RESERVE", 1) != 0;  // read per request: a getenv
    const bool unasked_off = reserve && model_opens_think && job.max_tokens != kMaxTokensUnset;
    if (!job.thinking && !unasked_off) return;
    const int cap = max_tokens - static_cast<int>(tona::answer_room(static_cast<size_t>(std::max(max_tokens, 0))));
    job.smp.think_budget = job.smp.think_budget < 0 ? cap : std::min(job.smp.think_budget, cap);
}

}  // namespace tona::server
