// Engine-side context compaction (#74): the hook that rewrites a request's history before the prompt is rendered, and
// the idle worker that summarizes finished sections between requests. Off unless TONA_LOOKBACK=1.
#pragma once

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>

#include "context/compactor.h"
#include "server/api.h"

namespace tona::server {

struct ServerContext;

struct ContextSettings {
    bool enabled = false;
    context::CompactParams params;
    size_t step_tokens = 6000;  // a section inside a long agent loop ends after this many tokens
    double idle_s = 5;          // pause after the last request before the engine summarizes a section
    double pre = 0.65;      // compact in a pause once the prompt passes this share of n_ctx (0: only at the trigger)
    bool prewarm = true;    // after such a compaction compute the rewritten prompt in the pause (warm-up job)
    bool summaries = true;  // false: digests only (ablation, no idle work)
    size_t min_model_tokens = 300;  // shorter sections get the digest, the model would add nothing
    size_t transcript_chars = 12000;
    // TONA_LOOKBACK=1, _AT (0.75), _HEAD (0.20), _TAIL (0.25), _STEP_TOKENS, _IDLE_S, _RANK=0, _SUMMARIES=0,
    // _WEIGHTS="relevance,age,trending", _PRE (0.65), _PREWARM=0, _RECALL=0, _RECALL_COVER (0.5)
    static ContextSettings from_env(int64_t n_ctx);
};

class ContextHook {
public:
    ContextHook(ServerContext& ctx, ContextSettings s);
    ~ContextHook();
    ContextHook(const ContextHook&) = delete;
    ContextHook& operator=(const ContextHook&) = delete;

    // Rewrites q.msgs when the session has a frozen head or the prompt nears the limit; thread-safe
    void rewrite(Request& q);
    json status() const;

private:
    void loop();
    bool summarize_one();
    bool digest_one();
    bool idle_answer(std::vector<Message> msgs, int max_tokens, std::string& out);
    bool warm(const Request& w, uint64_t session, uint64_t head);
    bool precompact_one();  // false: nothing to do or a request came
    context::TokenCounter counter() const;

    ServerContext& ctx_;
    ContextSettings set_;
    context::SessionStore store_;
    std::atomic<int64_t> compactions_{0}, rewritten_{0}, sections_summarized_{0}, digests_{0}, digest_steps_{0},
        idle_jobs_{0}, idle_cancelled_{0}, tokens_saved_{0}, precompactions_{0}, prewarms_{0}, recalls_{0};
    std::atomic<double> idle_gpu_s_{0};
    std::mutex last_mu_;
    std::optional<Request> last_;  // the newest request as the harness sent it, for the pre-compaction
    std::unordered_map<uint64_t, uint64_t> warmed_;  // session -> hash of the head that is already in the cache
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> quit_{false};
    std::thread th_;  // last: starts in the constructor
};

}  // namespace tona::server
