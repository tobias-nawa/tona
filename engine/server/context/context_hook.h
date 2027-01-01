// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Cooperative server-side hook for Lookback v2 (#74).
// Rewrites eligible histories via engine/context/ and runs cancellable idle summarization without ever waking an
// unloaded model (#311) or blocking live model hot-swap (#522) or foreground requests.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

#include "context/client_compact.h"
#include "context/compactor.h"
#include "context/ledger/ledger_guard.h"
#include "context/memory/project_memory.h"
#include "server/api.h"
#include "server/job.h"

namespace tona::server {

struct ModelSlot;
struct ServerContext;

enum class LookbackMode { Off, Auto, On };

const char* lookback_mode_name(LookbackMode m);
LookbackMode parse_lookback_mode(const char* raw);

inline constexpr double kIdleDelayDerived = -1.0;
inline constexpr double kIdleDelayMinS = 0.1;
inline constexpr double kIdleDelayMaxS = 0.5;
inline constexpr double kIdleDelayStartS = 0.25;
inline constexpr double kIdleDelayGapShare = 0.2;
inline constexpr size_t kIdleGapSamples = 8;

struct ContextSettings {
    LookbackMode mode = LookbackMode::Auto;
    context::CompactParams params;
    size_t max_sessions = context::default_max_sessions();
    size_t step_tokens = 6000;
    // Idle summaries start this long after the last request ended. Unset (negative), the delay is derived from the
    // gaps between requests: 20% of their median, between 0.1 s and 0.5 s, 0.25 s until enough gaps are seen. A
    // request cancels a running summary within one engine step, so a short delay costs little; TONA_LOOKBACK_IDLE_S
    // sets a fixed delay.
    double idle_s = kIdleDelayDerived;
    bool summaries = true;
    bool persist = true;
    std::string cache_dir;  // empty: default platform data dir (or TONA_LOOKBACK_CACHE_DIR)
    size_t min_model_tokens = 300;
    size_t transcript_chars = 12000;
    // A model summary of a section runs in chunks of about this many tokens, each its own short request that is kept
    // when a later one is cancelled (about 1 s of prefill and 2 s of output on the recorded Inkling runs: the
    // transcript limit over 8). TONA_LOOKBACK_CHUNK_TOKENS sets it; 0 summarizes the whole section in one request.
    size_t chunk_tokens = 1500;

    bool enabled() const { return mode != LookbackMode::Off; }
    // Reads TONA_LOOKBACK (default auto; inactive under TONA_DETERMINISTIC=1 when unset), _AT, _HEAD, _TAIL,
    // _MAX_SESSIONS, _STEP_TOKENS, _IDLE_S, _RANK, _SUMMARIES, _RECALL, _MASK_TOOLS, _PERSIST, _CACHE_DIR.
    static ContextSettings from_env(int64_t n_ctx);
};

// Derives the domain-separated Lookback tenant hash from HTTP auth headers (x-api-key / Bearer) and optional user ID.
uint64_t tenant_hash_for_request(const httplib::Request& req, std::string_view user_id = {});

// Derives Lookback tenant/session isolation scope from HTTP auth/session headers and OpenAI/Anthropic body fields.
context::SessionScope session_scope_from_request(const httplib::Request& req, const json& body, bool openai_format);

// The schema an idle call is held to: the ledger diff, the search words, or the summary text alone
enum class IdleAnswer { ledger_diff, words, summary_only };

class ContextHook {
public:
    // RAII guard held by foreground /v1/* requests; immediately cancels any running idle job on construction and
    // records foreground completion time on destruction.
    class ForegroundGuard {
    public:
        ForegroundGuard() = default;
        explicit ForegroundGuard(ContextHook* owner);
        ForegroundGuard(ForegroundGuard&& other) noexcept;
        ForegroundGuard& operator=(ForegroundGuard&& other) noexcept;
        ForegroundGuard(const ForegroundGuard&) = delete;
        ForegroundGuard& operator=(const ForegroundGuard&) = delete;
        ~ForegroundGuard();

    private:
        ContextHook* owner_ = nullptr;
    };

    ContextHook(ServerContext& ctx, ContextSettings s);
    ~ContextHook();
    ContextHook(const ContextHook&) = delete;
    ContextHook& operator=(const ContextHook&) = delete;

    // Signals foreground request start/end (cancels any active background Lookback job immediately).
    ForegroundGuard enter_foreground();

    // Immediately cancels any in-flight or queued background job (called on /admin/unload, /admin/switch, or shutdown).
    void cancel_background();

    // Rewrites q.msgs when the session has a frozen head or exceeds the trigger threshold. Thread-safe.
    void rewrite(const ModelSlot& slot, Request& q, const context::SessionScope& scope = {});

    // The same rewrite for counting: q.msgs becomes the history that rewrite() would send next, and nothing in the
    // store or the hook changes. A request of an unknown session, a compaction request and a helper request stay as
    // they are.
    void preview(const ModelSlot& slot, Request& q, const context::SessionScope& scope = {});

    // True only when no foreground request is active, idle pause has elapsed, and the slot is already Loaded without a
    // pending unload. Never triggers an on-demand model load.
    bool can_run_background(const ModelSlot& slot) const;

    // Registers an active background job so cancel_background() / enter_foreground() can abort it immediately.
    void track_bg_job(std::shared_ptr<Job> job);
    void clear_bg_job();

    // Builds the internal greedy, non-thinking idle summary request constrained by #540's ledger_diff JSON Schema.
    static Request make_idle_request(std::vector<Message> msgs, int max_tokens,
                                     IdleAnswer kind = IdleAnswer::ledger_diff);

    int64_t foreground_idle_ms() const;
    // Milliseconds of quiet before an idle summary may start (fixed setting, or derived from recent request gaps)
    int64_t idle_delay_ms() const;
    bool enabled() const { return set_.enabled(); }
    context::SessionStore& store() { return store_; }
    const context::SessionStore& store() const { return store_; }
    json status() const;
    // Project memory (#1642): the store of the notes, behind the same tenant as the sessions
    // Deleting chats (#1644): what Lookback and the project memory hold for the chat named by `session` (the text of
    // X-Tona-Chat or X-Tona-Session) goes. `forget_all` does it for every chat. Without a tenant it acts for every
    // tenant (every user id) of this server, as the delete route does; with one, nothing of another tenant is touched.
    struct Forgotten {
        size_t lookback = 0;     // sessions with their summaries and ledgers
        size_t memory = 0;       // project notes that came out of the chat
        size_t memory_kept = 0;  // notes from the chat that stay because the user asked for them
    };
    Forgotten forget_session(std::optional<uint64_t> tenant, const std::string& session);
    Forgotten forget_all(std::optional<uint64_t> tenant);
    context::ProjectMemory& memory() { return memory_; }
    const context::ProjectMemory& memory() const { return memory_; }
    // The judge of project memory (#1642): one idle forward pass over a sentence of the user and the class letters,
    // read as option probabilities. `ok` is false when the model is busy, not loaded, or a request came in.
    context::JudgeAnswer judge_sentence(ModelSlot& slot, std::string_view sentence, std::string_view message);
    // Judges what waits in the queue while the server is idle; returns how many entries it added.
    size_t judge_idle_pass();
    // The window and the counter the preview of a project's notes uses
    size_t memory_window(const ModelSlot& slot) const;
    context::TokenCounter memory_counter(const ModelSlot& slot) const { return counter_of(slot); }

private:
    struct RewriteOutcome {
        context::Ledger ledger;  // what the guard checks: session ledger plus the not yet extracted tail
        bool rewritten = false;
        bool replaced = false;       // the agent replaced its history with a summary
        context::GuardResult guard;  // what the guard found when it computed its block at this request
        bool guard_event = false;
        std::string guard_text;  // the block the head holds
    };

    RewriteOutcome rewrite_history(Request& q, const context::SessionScope& scope, const context::CompactParams& params,
                                   const context::TokenCounter& count);
    void guard_summary_conversation(Request& q, size_t system_index, const context::SessionScope& scope,
                                    const context::CompactParams& params, const context::TokenCounter& count);
    void note_guard(const context::GuardResult& g);
    json client_status() const;
    void leave_foreground();
    void note_request_gap(std::chrono::steady_clock::time_point now);
    void loop();
    bool summarize_one();
    bool summarize_chunk(ModelSlot& slot, const context::SummaryWork& work,
                         const std::vector<std::pair<size_t, size_t>>& chunks, std::vector<std::string>& outs);
    bool finish_summary(ModelSlot& slot, const context::SummaryWork& work, context::SectionSummary sm,
                        const std::vector<std::string>& outs);
    bool run_idle_job(ModelSlot& slot, std::vector<Message> msgs, int max_tokens, std::string& out);
    // A summary answer that is cut or does not parse: one more call for the summary text alone (no ledger items)
    std::string retry_summary(ModelSlot& slot, const std::vector<Message>& request);
    // The second, short call of a chunk: the search words of the section. Nothing here may fail the summary.
    std::string words_of_chunk(ModelSlot& slot, const std::vector<Message>& request, const std::string& answer,
                               const std::string& user_sample);
    // The same for any request; `prepare` may change the job before it is submitted
    bool run_idle_request(ModelSlot& slot, const Request& q, const std::function<void(Job&)>& prepare,
                          std::string& out);
    static context::TokenCounter counter_of(const ModelSlot& slot);

    ServerContext& ctx_;
    ContextSettings set_;
    context::SessionStore store_;
    context::ProjectMemory memory_;

    std::atomic<int64_t> compactions_{0};
    std::atomic<int64_t> rewritten_{0};
    std::atomic<int64_t> sections_summarized_{0};
    std::atomic<int64_t> digests_{0};
    std::atomic<int64_t> idle_jobs_{0};
    std::atomic<int64_t> summary_retries_{0};
    std::atomic<int64_t> summary_retries_kept_{0};
    std::atomic<int64_t> words_calls_{0};
    std::atomic<int64_t> words_ms_{0};
    std::atomic<int64_t> idle_cancelled_{0};
    std::atomic<int64_t> idle_held_{0};  // jobs the engine did not run because they would have lost a conversation
    std::atomic<int64_t> recalls_{0};
    std::atomic<int64_t> stray_changes_{0};  // prompts changed behind the head with no batch; must stay 0
    std::atomic<int64_t> masked_tools_{0};
    std::atomic<int64_t> upgraded_summaries_{0};
    std::atomic<int64_t> summary_requests_{0};  // agent compaction requests seen
    std::atomic<int64_t> resumes_{0};           // first requests after an agent compaction
    std::atomic<int64_t> side_requests_{0};     // helper requests kept out of the store
    std::atomic<int64_t> guard_checked_{0};
    std::atomic<int64_t> guard_missing_{0};
    std::atomic<int64_t> guard_added_{0};

    mutable std::mutex fg_mu_;
    int active_fg_ = 0;
    std::chrono::steady_clock::time_point last_fg_end_ = std::chrono::steady_clock::now();
    std::deque<int64_t> gaps_ms_;  // quiet time before each of the last requests (under fg_mu_)

    std::mutex bg_mu_;
    std::shared_ptr<Job> active_bg_job_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> quit_{false};
    std::thread th_;
};

}  // namespace tona::server
