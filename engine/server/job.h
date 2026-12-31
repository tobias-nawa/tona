// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One request on its way through the server: filled by the route, worked on by the engine thread, read by the
// route's HTTP thread
#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "media/image/image_tokens.h"
#include "models/chat/chat.h"
#include "server/api.h"
#include "server/cache/chat_tags.h"
#include "server/generator.h"

namespace httplib {
struct Request;
}

namespace tona::server {

// A generated token as the response shows it under `logprobs` (OpenAI chat completions): the text of the piece, its
// log-probability and the best alternatives (all from the raw logits of the model, token_logprob.h)
struct LoggedToken {
    std::string text;
    double logprob = 0;
    std::vector<std::pair<std::string, double>> top;
};

struct Job {
    std::vector<int32_t> prompt;
    // Images of the prompt: spans[i] covers its rows (virtual ids), images[spans[i].image] holds the pixels
    std::vector<vision::ImageSpan> spans;
    std::vector<ImagePart> images;
    int max_tokens = 1024;
    Sampling smp;
    std::vector<std::string> stops;
    std::atomic<bool> cancel{false};
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> pieces;
    bool started = false, done = false;
    Stop why = Stop::length;
    std::string stop_seq, error;
    PrefillInfo info;
    int out_tokens = 0, think_tokens = 0;  // think_tokens: those inside the <think> block
    double gen_s = 0;
    bool thinking = false;  // the answer starts inside the <think> block
    std::string effort;
    // Origin: project (X-Tona-Project or the working directory in the system prompt), Claude Code session and agent,
    // role main / subagent / auxiliary (the auto-mode reviewer) / warm (max_tokens 0); priority: auxiliary before main
    // before subagent before warm
    std::string project, session, agent, role = "main";
    std::vector<LoggedToken> logged;  // guarded by mu; filled only when the request asked for logprobs
    ChatMark mark;                    // whose conversation this is and whether it may be stored (cache/chat_tags.h)
    size_t ckpt_at = 0;               // token position of Request::ckpt_msg in prompt (0: none)
    bool warm = false;                // warm-up: computes the prompt and stores checkpoints, generates nothing
    bool held = false;                // a background job that was not run: it would have cost a conversation its state
    bool idle = false;                // background Lookback job: lowest priority, runs only when idle
    int prio() const { return idle ? 4 : warm ? 3 : role == "auxiliary" ? 0 : role == "subagent" ? 2 : 1; }
    // Warm-up result: prompt tokens the stored state covers now (all of them unless a real request interrupted it)
    size_t warm_done = 0;
    // For /status while the job runs: 0 waiting, 1 prefill, 2 decode, 3 parked; output count and start of the phase
    inline static std::atomic<int64_t> next_id{0};
    int64_t id = ++next_id;
    std::atomic<int> live_state{0}, live_out{0};
    std::atomic<double> live_t0{0};
    int attempt = 0;

    void push(std::string s) {
        {
            std::lock_guard lk(mu);
            pieces.push_back(std::move(s));
        }
        cv.notify_all();
    }
};

// The job to admit next: best priority first, in order within a level. A warm-up is taken only when `busy` is false
// (nothing else runs), so it never costs a running request a slice pause. q.end() if there is none.
std::deque<std::shared_ptr<Job>>::iterator next_job(std::deque<std::shared_ptr<Job>>& q, bool busy);

// Next waiting non-warm job eligible to enter a free slot at a prefill slice boundary: cancelled jobs, requests that
// outrank both the prefilling job and every active stream, or jobs whose new tokens satisfy short_enough. A job with
// images is never taken here.
std::deque<std::shared_ptr<Job>>::iterator next_slice_job(std::deque<std::shared_ptr<Job>>& q, int prefilling_prio,
                                                          int best_act_prio,
                                                          const std::function<bool(const Job&)>& short_enough);

// Header extractors shared between job origin tagging and Lookback session scoping (#767).
std::string extract_session_header(const httplib::Request& req);
std::string extract_agent_header(const httplib::Request& req);
// X-Tona-Session and X-Tona-Chat as tags, and tona_store (body) or X-Tona-Store (header); invalid_argument for a
// tona_store that is not a boolean
ChatMark chat_mark_of(const httplib::Request& req, const json& body);

// Origin from headers (X-Tona-Session, X-Tona-Agent, X-Tona-Role; or x-claude-code-session-id, -agent-id,
// -request-class) and project from X-Tona-Project, otherwise from "Primary working directory:" in the system prompt
void tag_origin(Job& j, const httplib::Request& req, const json& body);

// A client-chosen name (project, session, agent) as it may appear in the log: valid UTF-8, no control characters or
// brackets, at most 128 bytes. tag_origin applies it, so the log rows of the engine and of refusals carry the same
// name.
std::string log_label(std::string_view text);

// The row of a request refused because its prompt does not fit the window (the engine writes none for it), same label
// as the engine's Request row, without the time. log_refused writes it to stderr with the time.
std::string refused_row(const Job& j, size_t prompt_tokens, int64_t max_ctx);
void log_refused(const Job& j, size_t prompt_tokens, int64_t max_ctx);

// How the conversation of a request was found, as the tail of its Request row: from RAM, replayed (the CPU reference
// computes a restored conversation again), new, the displaced one saved, the checkpoint, the SSD
std::string describe_slot(const Job& j, int seqs, int slot);

// The row of a request that the client left while its prompt was computed: how far the prompt got, no content of it.
// log_stopped writes it to stderr with the time.
std::string stopped_row(const Job& j, size_t done);
void log_stopped(const Job& j, size_t done);

}  // namespace tona::server
