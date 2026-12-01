#include "server/context_hook.h"

#include <chrono>
#include <sstream>

#include "base/env.h"
#include "context/summary.h"
#include "models/chat/chat_tokens.h"
#include "server/http_util.h"
#include "server/request_options.h"
#include "server/server_context.h"

namespace tona::server {

namespace {

constexpr const char* kWeightNames = "relevance,age,trending,importance,stale,refetch,open,rating";

bool parse_weights(const char* text, context::RankWeights& w) {
    std::istringstream in(text);
    double v[8];
    char sep = 0;
    for (int i = 0; i < 8; i++)
        if (!(in >> v[i]) || (i < 7 && !(in >> sep && sep == ','))) return false;
    w.relevance = v[0], w.age = v[1], w.trending = v[2], w.importance = v[3];
    w.stale = v[4], w.refetch = v[5], w.open = v[6], w.rating = v[7];
    return true;
}

}  // namespace

ContextSettings ContextSettings::from_env(int64_t n_ctx) {
    ContextSettings s;
    s.enabled = tona::env::flag("TONA_LOOKBACK");
    auto& p = s.params;
    p.n_ctx = (size_t)n_ctx;
    p.trigger = tona::env::number("TONA_LOOKBACK_AT", p.trigger);
    p.digest_frac = tona::env::number("TONA_LOOKBACK_DIGEST", p.digest_frac);
    p.summary_frac = tona::env::number("TONA_LOOKBACK_HEAD", p.summary_frac);
    p.tail_frac = tona::env::number("TONA_LOOKBACK_TAIL", p.tail_frac);
    p.ranking = tona::env::integer("TONA_LOOKBACK_RANK", 1) != 0;
    p.recall = tona::env::integer("TONA_LOOKBACK_RECALL", 1) != 0;
    p.recall_cover = tona::env::number("TONA_LOOKBACK_RECALL_COVER", p.recall_cover);
    if (const char* w = tona::env::text("TONA_LOOKBACK_WEIGHTS"); w && !parse_weights(w, p.weights))
        fprintf(stderr, "TONA_LOOKBACK_WEIGHTS: expected %s, using the defaults\n", kWeightNames);
    p.weights.mmr = tona::env::number("TONA_LOOKBACK_MMR", p.weights.mmr);
    p.weights.knapsack = tona::env::integer("TONA_LOOKBACK_KNAPSACK", 1) != 0;
    s.step_tokens = (size_t)tona::env::integer("TONA_LOOKBACK_STEP_TOKENS", (int64_t)s.step_tokens);
    s.idle_s = tona::env::number("TONA_LOOKBACK_IDLE_S", s.idle_s);
    s.summaries = tona::env::integer("TONA_LOOKBACK_SUMMARIES", 1) != 0;
    s.pre = tona::env::number("TONA_LOOKBACK_PRE", s.pre);
    s.prewarm = tona::env::integer("TONA_LOOKBACK_PREWARM", 1) != 0;
    return s;
}

ContextHook::ContextHook(ServerContext& ctx, ContextSettings s)
    : ctx_(ctx), set_(std::move(s)), store_(8, set_.step_tokens), th_([this] { loop(); }) {}

ContextHook::~ContextHook() {
    {
        std::lock_guard lk(mu_);  // the loop checks quit_ under the lock before it waits
        quit_ = true;
    }
    cv_.notify_all();
    th_.join();
}

context::TokenCounter ContextHook::counter() const {
    const tona::Tokenizer* tok = ctx_.tok.get();
    return [tok](const std::string& text) { return tok->encode(text, Tokenizer::Special::none).size(); };
}

void ContextHook::rewrite(Request& q) {
    if (set_.pre > 0 && !q.warm) {
        std::lock_guard lk(last_mu_);
        last_ = q;
    }
    const auto count = counter();
    const size_t overhead = count(q.tools.dump()) + 64;
    const context::Snapshot snap = store_.observe(q.msgs, count);
    context::Compacted c = context::compact(snap, q.msgs, overhead, set_.params, count);
    if (c.recall_changed && !c.fresh) {
        store_.set_recalled(snap.id, c.recalled);
        recalls_++;
    }
    if (c.fresh) {
        store_.set_frozen(snap.id, c.frozen);
        compactions_++;
        digests_ += (int64_t)c.digests;
        fprintf(stderr, "%s Context compacted: %zu old sections, %zu kept (%zu as digest), prompt about %zu tokens\n",
                hms().c_str(), c.sections_old, c.sections_kept, c.digests, c.prompt_tokens);
    }
    if (!c.rewritten) return;
    rewritten_++;
    q.msgs = std::move(c.msgs);
}

json ContextHook::status() const {
    return {{"enabled", true},
            {"sessions", store_.sessions()},
            {"pending_sections", store_.pending_sections()},
            {"compactions", compactions_.load()},
            {"requests_rewritten", rewritten_.load()},
            {"sections_summarized", sections_summarized_.load()},
            {"digests", digests_.load()},
            {"digest_steps", digest_steps_.load()},
            {"idle_jobs", idle_jobs_.load()},
            {"idle_cancelled", idle_cancelled_.load()},
            {"recalls", recalls_.load()},
            {"precompactions", precompactions_.load()},
            {"prewarms", prewarms_.load()},
            {"idle_gpu_s", idle_gpu_s_.load()}};
}

void ContextHook::loop() {
    std::unique_lock lk(mu_);
    while (!quit_) {
        cv_.wait_for(lk, std::chrono::milliseconds(250));
        if (quit_ || !set_.summaries || !ctx_.engine) continue;
        const int64_t idle = ctx_.engine->idle_ms();
        if (idle < (int64_t)(set_.idle_s * 1000)) continue;
        lk.unlock();
        try {
            while (summarize_one() || digest_one()) {
            }
            while (precompact_one()) {
            }
        } catch (const std::exception& e) {
            fprintf(stderr, "%s Section summary failed: %s\n", hms().c_str(), e.what());
        }
        lk.lock();
    }
}

// One model answer in idle time: false if a request interrupted the job (the work is tried again later)
bool ContextHook::idle_answer(std::vector<Message> msgs, int max_tokens, std::string& out) {
    Request q;
    q.msgs = std::move(msgs);
    q.thinking = false, q.max_tokens = max_tokens, q.temperature = 0;
    auto job = std::make_shared<Job>();
    job->prompt = prompt_of(ctx_, q);
    configure_job(*job, q);
    job->idle = true, job->role = "idle";
    idle_jobs_++;
    ctx_.engine->submit(job);
    const auto parser = ctx_.chat->make_parser(false, json::array());
    const auto take = [&](const std::vector<OutputParser::Event>& ev) {
        for (const auto& e : ev)
            if (e.kind == OutputParser::Event::text) out += e.delta;
    };
    drain(*job, [&](const std::string& s) { return take(parser->feed(s)), !quit_; }, [] { return true; });
    take(parser->finish());
    idle_gpu_s_ = idle_gpu_s_.load() + job->info.seconds + job->gen_s;
    if (job->cancel || !job->error.empty()) return idle_cancelled_++, false;
    return true;
}

// One step of the rolling overview: false if there is none, or a request interrupted the job
bool ContextHook::digest_one() {
    const auto work = store_.next_digest_work();
    if (!work || set_.params.digest_frac <= 0) return false;
    const size_t words = (size_t)(0.6 * set_.params.digest_frac * set_.params.summary_frac * (double)set_.params.n_ctx);
    std::string out;
    if (!idle_answer(context::digest_request(work->digest, work->section_summary, words), 700, out)) return false;
    digest_steps_++;
    return store_.store_digest(work->session, out.size() < 40 ? work->digest : out, work->sections);
}

// One section: false if there is none, or a request interrupted the job (the section is tried again later)
bool ContextHook::summarize_one() {
    const auto work = store_.next_work();
    if (!work) return false;
    context::SectionSummary sm;
    std::string edits;
    if (work->tokens < set_.min_model_tokens) {
        sm.text = context::digest(work->msgs);
        sm.scope = context::scope_of("", work->msgs);
        digests_++;
        return store_.store_summary(work->session, work->key, std::move(sm), edits, set_.params.evergreen_chars);
    }
    std::string out;
    if (!idle_answer(
            context::summary_request(work->msgs, work->evergreen_listing, set_.transcript_chars, work->previous), 600,
            out))
        return false;
    context::SummaryResult r = context::finish_summary(out, work->msgs);
    if (!r.model) digests_++;
    sections_summarized_++;
    sm.text = std::move(r.text), sm.model = r.model, sm.rating = r.rating, sm.scope = std::move(r.scope);
    return store_.store_summary(work->session, work->key, std::move(sm), r.edits, set_.params.evergreen_chars);
}

}  // namespace tona::server

namespace tona::server {

// Compacts the newest request in a pause and computes the rewritten prompt, so the request that would cross the
// trigger finds its head in the cache (a warm-up job gives way to any request at a slice boundary)
bool ContextHook::precompact_one() {
    if (set_.pre <= 0 || !ctx_.engine || ctx_.engine->idle_ms() < (int64_t)(set_.idle_s * 1000)) return false;
    std::optional<Request> q;
    {
        std::lock_guard lk(last_mu_);
        q = last_;
    }
    if (!q || store_.pending_sections() > 0) return false;
    const auto count = counter();
    const context::Snapshot snap = store_.observe(q->msgs, count);
    context::CompactParams p = set_.params;
    p.trigger = set_.pre;
    p.recall = false;  // the warmed prefix is the head, a recalled block depends on the request
    const context::Compacted c = context::compact(snap, q->msgs, count(q->tools.dump()) + 64, p, count);
    if (!c.rewritten) return false;
    if (c.recall_changed && !c.fresh) {
        store_.set_recalled(snap.id, c.recalled);
        recalls_++;
    }
    if (c.fresh) {
        store_.set_frozen(snap.id, c.frozen);
        precompactions_++;
    }
    const uint64_t head = context::hash64(c.fresh ? c.frozen.head.back().content : snap.frozen.head.back().content);
    if (!set_.prewarm || warmed_[snap.id] == head) return false;
    Request w = *q;
    w.msgs = c.msgs;
    return warm(w, snap.id, head);
}

// A warm-up job for the rewritten prompt; true once the whole prompt is computed
bool ContextHook::warm(const Request& w, uint64_t session, uint64_t head) {
    auto job = std::make_shared<Job>();
    job->prompt = prompt_of(ctx_, w);
    job->warm = true, job->role = "warm";
    ctx_.engine->submit(job);
    drain(*job, [](const std::string&) { return true; }, [] { return true; });
    if (!job->error.empty() || job->cancel || job->info.aborted) return false;
    warmed_[session] = head;
    prewarms_++;
    return true;
}

}  // namespace tona::server
