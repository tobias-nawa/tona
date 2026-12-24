// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/context/context_hook.h"

#include <algorithm>
#include <cctype>
#include <filesystem>

#include "base/env.h"
#include "base/lookback_paths.h"
#include "base/sha256.h"
#include "context/ledger.h"
#include "context/ledger_guard.h"
#include "context/persist.h"
#include "context/summary.h"
#include "server/api_internal.h"
#include "server/http_util.h"
#include "server/request_options.h"
#include "server/schema/json_schema.h"
#include "server/server_context.h"

namespace tona::server {

namespace {

std::string lower_str(const char* raw) {
    if (!raw) return "";
    std::string s(raw);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

// The project files sit in a folder of their own next to the session store (the store never reads below it). With
// persistence off there is no folder, so no project memory.
std::filesystem::path memory_dir(const ContextSettings& s) {
    if (!s.persist) return {};
    return (s.cache_dir.empty() ? tona::base::lookback_cache_dir() : std::filesystem::path(s.cache_dir)) / "projects";
}

std::shared_ptr<context::PersistStore> make_persist_store(const ContextSettings& s) {
    if (!s.persist) return nullptr;
    context::PersistConfig cfg;
    cfg.enabled = true;
    if (!s.cache_dir.empty()) cfg.dir = s.cache_dir;
    return std::make_shared<context::PersistStore>(std::move(cfg));
}

}  // namespace

const char* lookback_mode_name(LookbackMode m) {
    switch (m) {
        case LookbackMode::Off:
            return "off";
        case LookbackMode::Auto:
            return "auto";
        case LookbackMode::On:
            return "on";
    }
    return "off";
}

LookbackMode parse_lookback_mode(const char* raw) {
    const std::string v = lower_str(raw);
    if (v.empty() || v == "auto") return LookbackMode::Auto;
    if (v == "off" || v == "0" || v == "false" || v == "no") return LookbackMode::Off;
    if (v == "on" || v == "1" || v == "true" || v == "yes") return LookbackMode::On;
    return LookbackMode::Auto;
}

// TONA_LOOKBACK_RECALL_WORDS: comma list of identifiers (split snake_case and camelCase), stem (light English
// stemming), unicode (words of any script, case folding, character pairs for Han/kana/Thai), start (words that start
// alike match), inside (a word inside another matches), requests (words of most earlier requests count less),
// unknown=<n> (share of its mass that a word no section holds counts), known (the share found counts words that
// occur in the archive) and words (search-only words of the sections count when nothing else is found)
namespace {

void parse_recall_words(std::string_view list, context::CompactParams& p) {
    p.recall_words = {};
    p.recall_shared_start = false;
    p.recall_unknown_weight = 1.0;
    p.recall_search_fallback = false;
    while (!list.empty()) {
        const size_t cut = std::min(list.find(','), list.size());
        const std::string_view w = list.substr(0, cut);
        if (w == "identifiers")
            p.recall_words.split_identifiers = true;
        else if (w == "stem")
            p.recall_words.stem = true;
        else if (w == "unicode")
            p.recall_words.unicode = true;
        else if (w == "start")
            p.recall_shared_start = true;
        else if (w == "inside")
            p.recall_contained = true;
        else if (w == "requests")
            p.recall_request_weight = true;
        else if (w.starts_with("unknown="))
            p.recall_unknown_weight = std::strtod(std::string(w.substr(8)).c_str(), nullptr);
        else if (w == "known")
            p.recall_cover_known = true;
        else if (w == "words")
            p.recall_search_fallback = true;
        list.remove_prefix(std::min(cut + 1, list.size()));
    }
}

}  // namespace

ContextSettings ContextSettings::from_env(int64_t n_ctx) {
    ContextSettings s;
    const bool deterministic = tona::env::flag("TONA_DETERMINISTIC");
    if (const char* raw = tona::env::text("TONA_LOOKBACK")) {
        s.mode = parse_lookback_mode(raw);
    } else {
        // Default Auto in production, but stay inactive under TONA_DETERMINISTIC=1 unless explicitly requested so
        // golden token checks remain bit-identical.
        s.mode = deterministic ? LookbackMode::Off : LookbackMode::Auto;
    }
    auto& p = s.params;
    p.n_ctx = static_cast<size_t>(std::max<int64_t>(0, n_ctx));
    p.trigger = tona::env::number("TONA_LOOKBACK_AT", p.trigger);
    p.summary_frac = tona::env::number("TONA_LOOKBACK_HEAD", p.summary_frac);
    p.tail_frac = tona::env::number("TONA_LOOKBACK_TAIL", p.tail_frac);
    p.ranking = tona::env::integer("TONA_LOOKBACK_RANK", 1) != 0;
    p.recall = tona::env::integer("TONA_LOOKBACK_RECALL", 1) != 0;
    p.recall_cover = tona::env::number("TONA_LOOKBACK_RECALL_COVER", p.recall_cover);
    if (const char* words = tona::env::text("TONA_LOOKBACK_RECALL_WORDS")) parse_recall_words(words, p);
    p.mask_tools = tona::env::integer("TONA_LOOKBACK_MASK_TOOLS", 1) != 0;
    s.max_sessions = context::default_max_sessions();
    if (tona::env::text("TONA_LOOKBACK_MAX_SESSIONS") != nullptr) {
        s.max_sessions = static_cast<size_t>(std::max<int64_t>(
            1, tona::env::integer("TONA_LOOKBACK_MAX_SESSIONS", static_cast<int64_t>(s.max_sessions))));
    }
    s.step_tokens = static_cast<size_t>(std::max<int64_t>(512, tona::env::integer("TONA_LOOKBACK_STEP_TOKENS", 6000)));
    if (tona::env::text("TONA_LOOKBACK_IDLE_S") != nullptr) {
        s.idle_s = std::max(0.0, tona::env::number("TONA_LOOKBACK_IDLE_S", kIdleDelayStartS));
    }
    s.summaries = tona::env::integer("TONA_LOOKBACK_SUMMARIES", 1) != 0;
    s.chunk_tokens = static_cast<size_t>(
        std::max<int64_t>(0, tona::env::integer("TONA_LOOKBACK_CHUNK_TOKENS", static_cast<int64_t>(s.chunk_tokens))));
    if (tona::env::text("TONA_LOOKBACK_PERSIST") != nullptr) {
        s.persist = tona::env::integer("TONA_LOOKBACK_PERSIST", 1) != 0;
    } else {
        s.persist = !deterministic;
    }
    if (const char* dir = tona::env::text("TONA_LOOKBACK_CACHE_DIR")) s.cache_dir = dir;
    return s;
}

ContextHook::ForegroundGuard::ForegroundGuard(ContextHook* owner) : owner_(owner) {
    if (owner_) {
        {
            std::lock_guard lk(owner_->fg_mu_);
            if (owner_->active_fg_ == 0) owner_->note_request_gap(std::chrono::steady_clock::now());
            owner_->active_fg_++;
        }
        owner_->cancel_background();
    }
}

ContextHook::ForegroundGuard::ForegroundGuard(ForegroundGuard&& other) noexcept : owner_(other.owner_) {
    other.owner_ = nullptr;
}

ContextHook::ForegroundGuard& ContextHook::ForegroundGuard::operator=(ForegroundGuard&& other) noexcept {
    if (this != &other) {
        if (owner_) owner_->leave_foreground();
        owner_ = other.owner_;
        other.owner_ = nullptr;
    }
    return *this;
}

ContextHook::ForegroundGuard::~ForegroundGuard() {
    if (owner_) owner_->leave_foreground();
}

ContextHook::ContextHook(ServerContext& ctx, ContextSettings s)
    : ctx_(ctx),
      set_(std::move(s)),
      store_(set_.max_sessions, set_.step_tokens, context::default_archive_cap(), make_persist_store(set_)),
      memory_(memory_dir(set_)),
      th_([this] { loop(); }) {
    store_.set_term_options(set_.params.recall_words);
    // The loaded model judges what the user's own sentences say, in idle time (TONA_MEMORY_JUDGE=0 leaves it to the
    // phrase tables alone: the sentences they find become noted entries)
    memory_.set_judge_enabled(set_.summaries && tona::env::integer("TONA_MEMORY_JUDGE", 1) != 0);
}

ContextHook::~ContextHook() {
    {
        std::lock_guard lk(mu_);
        quit_ = true;
    }
    cancel_background();
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

ContextHook::ForegroundGuard ContextHook::enter_foreground() { return ForegroundGuard(this); }

void ContextHook::leave_foreground() {
    {
        std::lock_guard lk(fg_mu_);
        if (active_fg_ > 0) active_fg_--;
        if (active_fg_ == 0) last_fg_end_ = std::chrono::steady_clock::now();
    }
    cv_.notify_all();  // the worker re-arms its timer from this moment
}

// Quiet time before a request that follows another one (called under fg_mu_). Only gaps inside a work session count:
// a gap of minutes means the user went away, not that the agent was running a tool.
void ContextHook::note_request_gap(std::chrono::steady_clock::time_point now) {
    constexpr int64_t kSessionGapCapMs = 30000;
    const int64_t gap = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_fg_end_).count();
    if (gap < 0 || gap > kSessionGapCapMs) return;
    gaps_ms_.push_back(gap);
    while (gaps_ms_.size() > kIdleGapSamples) gaps_ms_.pop_front();
}

int64_t ContextHook::idle_delay_ms() const {
    if (set_.idle_s >= 0.0) return static_cast<int64_t>(set_.idle_s * 1000.0);
    std::lock_guard lk(fg_mu_);
    if (gaps_ms_.size() < 3) return static_cast<int64_t>(kIdleDelayStartS * 1000.0);
    std::vector<int64_t> g(gaps_ms_.begin(), gaps_ms_.end());
    std::nth_element(g.begin(), g.begin() + static_cast<ptrdiff_t>(g.size() / 2), g.end());
    const double median_s = static_cast<double>(g[g.size() / 2]) / 1000.0;
    return static_cast<int64_t>(std::clamp(median_s * kIdleDelayGapShare, kIdleDelayMinS, kIdleDelayMaxS) * 1000.0);
}

void ContextHook::cancel_background() {
    std::lock_guard lk(bg_mu_);
    if (active_bg_job_) {
        active_bg_job_->cancel = true;
        active_bg_job_->cv.notify_all();
    }
}

void ContextHook::track_bg_job(std::shared_ptr<Job> job) {
    std::lock_guard lk(bg_mu_);
    active_bg_job_ = std::move(job);
}

void ContextHook::clear_bg_job() {
    std::lock_guard lk(bg_mu_);
    active_bg_job_.reset();
}

int64_t ContextHook::foreground_idle_ms() const {
    std::lock_guard lk(fg_mu_);
    if (active_fg_ > 0) return -1;
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - last_fg_end_)
        .count();
}

bool ContextHook::can_run_background(const ModelSlot& slot) const {
    if (quit_ || !set_.enabled() || !set_.summaries) return false;
    const int64_t idle_ms = foreground_idle_ms();
    if (idle_ms < idle_delay_ms()) return false;
    ModelLifecycle::Lease lease;
    if (slot.lifecycle) {
        const LifecycleSnapshot snap = slot.lifecycle->snapshot();
        // Never wake an Unloaded/Loading/Unloading/Exiting model, and immediately yield when unload is pending (#311)
        if (snap.state != ModelState::Loaded || snap.unload_pending || snap.active_leases > 0) return false;
        lease = slot.lifecycle->try_lease(true);
        if (!lease) return false;
    }
    return slot.engine != nullptr && slot.tok != nullptr && slot.chat != nullptr;
}

context::TokenCounter ContextHook::counter_of(const ModelSlot& slot) {
    const tona::Tokenizer* tok = slot.tok.get();
    if (!tok) {
        return [](const std::string& text) { return (text.size() + 3) / 4; };
    }
    return [tok](const std::string& text) { return tok->encode(text, Tokenizer::Special::none).size(); };
}

json ContextHook::client_status() const {
    return {{"summary_requests", summary_requests_.load()}, {"resumes", resumes_.load()},
            {"side_requests", side_requests_.load()},       {"guard_checked", guard_checked_.load()},
            {"guard_missing", guard_missing_.load()},       {"guard_added", guard_added_.load()}};
}

json ContextHook::status() const {
    return {{"mode", lookback_mode_name(set_.mode)},
            {"enabled", set_.enabled()},
            {"persist", set_.persist},
            {"mask_tools", set_.params.mask_tools},
            {"max_sessions", store_.max_sessions()},
            {"archive_cap_bytes", store_.archive_cap()},
            {"total_archive_cap_bytes", store_.total_archive_cap()},
            {"sessions", store_.sessions()},
            {"pending_sections", store_.pending_sections()},
            {"compactions", compactions_.load()},
            {"requests_rewritten", rewritten_.load()},
            {"sections_summarized", sections_summarized_.load()},
            {"digests", digests_.load()},
            {"idle_jobs", idle_jobs_.load()},
            {"words_calls", words_calls_.load()},
            {"words_ms", words_ms_.load()},
            {"idle_cancelled", idle_cancelled_.load()},
            {"recalls", recalls_.load()},
            {"head_changes_without_batch", stray_changes_.load()},
            {"masked_tools", masked_tools_.load()},
            {"upgraded_summaries", upgraded_summaries_.load()},
            {"idle_delay_ms", idle_delay_ms()},
            {"client_compaction", client_status()},
            {"project_memory", memory_.status()}};
}

void ContextHook::loop() {
    std::unique_lock lk(mu_);
    while (!quit_) {
        // Wake when the quiet time since the last request reaches the idle delay, else every 250 ms
        const int64_t idle = foreground_idle_ms();
        const int64_t delay = idle_delay_ms();
        const int64_t wait_ms = idle >= 0 && idle < delay ? std::max<int64_t>(10, delay - idle) : 250;
        cv_.wait_for(lk, std::chrono::milliseconds(wait_ms));
        if (quit_ || !set_.enabled() || !set_.summaries) continue;
        lk.unlock();
        try {
            while (!quit_ && summarize_one()) {
            }
            if (!quit_) judge_idle_pass();
        } catch (const std::exception& e) {
            fprintf(stderr, "%s Lookback v2 idle summary failed: %s\n", hms().c_str(), e.what());
        }
        lk.lock();
    }
}

Request ContextHook::make_idle_request(std::vector<Message> msgs, int max_tokens, bool words) {
    static const std::shared_ptr<const schema::CompiledSchema> kSchema =
        schema::compile_json_schema(context::ledger_diff_json_schema());
    static const std::shared_ptr<const schema::CompiledSchema> kWordsSchema =
        schema::compile_json_schema(context::words_json_schema());
    Request q;
    q.msgs = std::move(msgs);
    q.thinking = false;
    q.max_tokens = max_tokens;
    q.temperature = 0;
    q.response_format = ResponseFormatKind::json_schema;
    q.response_schema_name = words ? "search_words" : "ledger_diff";
    q.response_schema_strict = true;
    q.response_schema = words ? kWordsSchema : kSchema;
    return q;
}

static bool idle_preempted(const ModelSlot& slot, bool quit, int64_t idle_ms, bool cancelled) {
    const bool unload_pending = slot.lifecycle && slot.lifecycle->snapshot().unload_pending;
    return quit || idle_ms < 0 || unload_pending || cancelled;
}

bool ContextHook::run_idle_job(ModelSlot& slot, std::vector<Message> msgs, int max_tokens, std::string& out) {
    return run_idle_request(slot, make_idle_request(std::move(msgs), max_tokens), nullptr, out);
}

bool ContextHook::run_idle_request(ModelSlot& slot, const Request& q, const std::function<void(Job&)>& prepare,
                                   std::string& out) {
    // Non-blocking lease: succeeds ONLY if already Loaded and not draining; never triggers a load (#311)
    ModelLifecycle::Lease lease;
    if (slot.lifecycle) {
        lease = slot.lifecycle->try_lease(true);
        if (!lease) return false;
    }
    if (!slot.engine || !slot.tok || !slot.chat) return false;

    auto job = std::make_shared<Job>();
    job->prompt = prompt_of(slot, q);
    configure_job(*job, q);
    if (prepare) prepare(*job);
    job->idle = true;
    job->role = "idle";
    idle_jobs_++;
    track_bg_job(job);
    // Re-check cancellation signals after publishing active_bg_job_ so a foreground request, unload, or shutdown that
    // raced with prompt_of() cannot miss this job before it enters the engine queue.
    if (idle_preempted(slot, quit_.load(), foreground_idle_ms(), job->cancel.load())) {
        clear_bg_job();
        idle_cancelled_++;
        return false;
    }
    slot.engine->submit(job);

    const auto parser = slot.chat->make_parser(false, json::array());
    const auto take = [&](const std::vector<OutputParser::Event>& ev) {
        for (const auto& e : ev) {
            if (e.kind == OutputParser::Event::text) out += e.delta;
        }
    };
    drain(
        *job, [&](const std::string& s) { return take(parser->feed(s)), !quit_ && !job->cancel; },
        [&] { return !quit_ && !job->cancel; });
    take(parser->finish());
    clear_bg_job();

    if (job->cancel || !job->error.empty()) {
        idle_cancelled_++;
        return false;
    }
    return true;
}

bool ContextHook::summarize_one() {
    const auto slot_ptr = ctx_.active();
    ModelSlot& slot = *slot_ptr;
    if (!can_run_background(slot)) return false;
    const auto work = store_.next_work();
    if (!work) return false;

    context::SectionSummary sm;
    if (work->tokens < set_.min_model_tokens) {
        sm.text = context::digest(work->msgs);
        sm.scope = context::scope_of("", work->msgs);
        digests_++;
        return store_.store_summary(work->session, work->key, std::move(sm), "");
    }

    // A coding agent that is in the middle of its tool loop (the activity tracker keeps it active for 30 s after a tool
    // call) asks again within seconds, and a model summary takes longer: it would be cancelled every time, and only
    // cost energy. The model summaries run in the pause after a turn ended.
    if (ctx_.coding.active()) return false;

    const auto chunks = context::section_chunks(work->msgs, set_.chunk_tokens, counter_of(slot));
    std::vector<std::string> outs = store_.partial_chunks(work->session, work->key, chunks.size());
    if (outs.size() < chunks.size()) {
        if (!summarize_chunk(slot, *work, chunks, outs)) return false;
        if (outs.size() < chunks.size()) return true;  // the rest follows in the next pause
    }
    return finish_summary(slot, *work, sm, outs);
}

// The second call of a chunk (#1637): the same conversation goes on with the summary as the model's turn and a short
// instruction, so only the instruction is computed. A cut summary gets no words call, and a dropped, cancelled or
// broken call leaves the section without words, as before. The time of the call is counted for the status.
std::string ContextHook::words_of_chunk(ModelSlot& slot, const std::vector<Message>& request, const std::string& answer,
                                        const std::string& user_sample) {
    if (!json::accept(answer)) return {};
    const auto t0 = std::chrono::steady_clock::now();
    std::string out;
    const bool done = run_idle_request(slot,
                                       make_idle_request(context::words_request(request, answer, user_sample),
                                                         static_cast<int>(context::kWordsAnswerTokens), true),
                                       nullptr, out);
    words_ms_ += std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    words_calls_++;
    return done ? out : std::string{};
}

// One chunk of a section summary; a finished chunk is kept, so a cancelled job loses at most the chunk it was on.
bool ContextHook::summarize_chunk(ModelSlot& slot, const context::SummaryWork& work,
                                  const std::vector<std::pair<size_t, size_t>>& chunks,
                                  std::vector<std::string>& outs) {
    const auto [first, last] = chunks[outs.size()];
    const std::vector<Message> part(work.msgs.begin() + static_cast<ptrdiff_t>(first),
                                    work.msgs.begin() + static_cast<ptrdiff_t>(last));
    std::string previous = work.previous;
    if (!outs.empty()) {
        context::Ledger probe;
        const auto prior = probe.apply_json_diff(outs.back(), work.section_id);
        if (!prior.section_summary.empty()) previous = prior.section_summary;
    }
    std::string out;
    const std::vector<Message> request = context::summary_request_in(part, work.ledger, set_.transcript_chars, previous,
                                                                     set_.params.n_ctx, counter_of(slot));
    if (!run_idle_job(slot, request, context::kSummaryAnswerTokens, out)) return false;
    const std::string words = words_of_chunk(slot, request, out, work.user_sample);
    if (!words.empty()) out = context::with_words(out, words);
    store_.add_partial_chunk(work.session, work.key, chunks.size(), out);
    outs.push_back(std::move(out));
    return true;
}

// All chunks are done: the summary is their texts in order plus the trail of the whole section; every diff is applied.
bool ContextHook::finish_summary(ModelSlot& slot, const context::SummaryWork& work, context::SectionSummary sm,
                                 const std::vector<std::string>& outs) {
    std::string section_text;
    for (const auto& m : work.msgs) section_text += context::transcript(m, 1500);
    std::string joined;
    bool parsed = false;
    for (const auto& out : outs) {
        context::Ledger probe;
        const auto diff = probe.apply_json_diff(out, work.section_id, "", section_text);
        parsed = parsed || diff.parsed_json || !diff.section_summary.empty();
        if (!diff.section_summary.empty()) joined += (joined.empty() ? "" : "\n") + diff.section_summary;
    }
    sm.scope = context::scope_of(joined, work.msgs);
    sm.model = parsed;
    if (sm.model) {
        sm.model_id = slot_model_id(ctx_, slot);
        if (work.is_upgrade) upgraded_summaries_++;
    }
    sm.text = joined.empty() ? context::digest(work.msgs) : joined + "\n" + context::artifact_trail(work.msgs);
    if (!sm.model) digests_++;
    sections_summarized_++;
    return store_.store_summary_parts(work.session, work.key, std::move(sm), outs);
}

}  // namespace tona::server
