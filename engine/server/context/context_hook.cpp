// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/context/context_hook.h"

#include <algorithm>
#include <cctype>

#include "base/env.h"
#include "base/sha256.h"
#include "context/ledger.h"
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

std::string trim_ascii(std::string_view s) {
    size_t first = 0;
    while (first < s.size() && std::isspace(static_cast<unsigned char>(s[first])) != 0) first++;
    size_t last = s.size();
    while (last > first && std::isspace(static_cast<unsigned char>(s[last - 1])) != 0) last--;
    return std::string(s.substr(first, last - first));
}

std::string extract_auth_credential(const httplib::Request& req) {
    std::string tok = trim_ascii(req.get_header_value("x-api-key"));
    if (!tok.empty()) return tok;
    const std::string auth = trim_ascii(req.get_header_value("Authorization"));
    constexpr std::string_view kBearer = "bearer ";
    if (auth.size() <= kBearer.size()) return {};
    for (size_t i = 0; i < kBearer.size(); i++) {
        if (std::tolower(static_cast<unsigned char>(auth[i])) != kBearer[i]) return {};
    }
    return trim_ascii(std::string_view(auth).substr(kBearer.size()));
}

std::string extract_user_id(const json& body, bool openai_format) {
    if (!body.is_object()) return {};
    if (openai_format) {
        if (body.contains("user") && body["user"].is_string()) return trim_ascii(body["user"].get<std::string>());
        return {};
    }
    if (body.contains("metadata") && body["metadata"].is_object()) {
        const json& meta = body["metadata"];
        if (meta.contains("user_id") && meta["user_id"].is_string()) {
            return trim_ascii(meta["user_id"].get<std::string>());
        }
    }
    return {};
}

// Non-reversible domain-separated SHA-256 tenant hash (returns 0 only when both auth credential and user ID are empty).
uint64_t hash_tenant_identity(std::string_view api_token, std::string_view user_id) {
    if (api_token.empty() && user_id.empty()) return 0;
    tona::Sha256 sha;
    constexpr std::string_view kDomain = "tona-lookback-tenant-v1";
    sha.update(kDomain.data(), kDomain.size());
    const uint64_t tok_len = api_token.size();
    sha.update(&tok_len, sizeof(tok_len));
    if (!api_token.empty()) sha.update(api_token.data(), api_token.size());
    const uint64_t uid_len = user_id.size();
    sha.update(&uid_len, sizeof(uid_len));
    if (!user_id.empty()) sha.update(user_id.data(), user_id.size());
    const tona::Sha256Digest d = sha.finish();
    uint64_t out = 0;
    for (size_t i = 0; i < 8; i++) out |= static_cast<uint64_t>(d[i]) << (i * 8);
    return out != 0 ? out : 1;
}

std::shared_ptr<context::PersistStore> make_persist_store(const ContextSettings& s) {
    if (!s.persist) return nullptr;
    context::PersistConfig cfg;
    cfg.enabled = true;
    if (!s.cache_dir.empty()) cfg.dir = s.cache_dir;
    return std::make_shared<context::PersistStore>(std::move(cfg));
}

struct MultimodalView {
    std::vector<Message> clean;
    const std::vector<Message>* orig = nullptr;
    bool active = false;
    const std::vector<Message>& msgs() const { return active ? clean : *orig; }
};

// Unescapes literal "\x1f\x1f" -> "\x1f" and replaces active image marks with "[image]" for plain-text SessionStore.
MultimodalView prepare_context_view(const Request& q) {
    if (q.images.empty()) return {{}, &q.msgs, false};
    std::vector<bool> used(std::min(q.images.size(), kMaxRequestImages), false);
    MultimodalView mv{q.msgs, &q.msgs, true};
    for (Message& m : mv.clean) {
        if (m.content.contains('\x1f')) m.content = strip_image_marks(m.content, used, "[image]");
    }
    return mv;
}

size_t compaction_cut(const context::Snapshot& snap, const context::Compacted& c, const std::vector<Message>& clean) {
    if (c.fresh) return c.frozen.cut;
    if (snap.frozen.valid() && snap.frozen.cut <= clean.size()) return snap.frozen.cut;
    if (!c.recalled.keys.empty()) return context::body_start(clean);
    return 0;
}

// Restores multimodal marks on verbatim messages and escapes literal "\x1f" in synthetic or rewritten messages.
void restore_multimodal_messages(const std::vector<Message>& orig, const MultimodalView& mv,
                                 const context::Snapshot& snap, context::Compacted& c) {
    if (!mv.active) return;
    const size_t cut = std::min(compaction_cut(snap, c, mv.clean), mv.clean.size());
    const size_t body = context::body_start(mv.clean);
    const size_t tail_len = mv.clean.size() - cut;
    const size_t tail_begin = c.msgs.size() >= tail_len ? c.msgs.size() - tail_len : c.msgs.size();
    for (size_t i = 0; i < c.msgs.size(); i++) {
        const size_t qi = i >= tail_begin ? cut + (i - tail_begin) : i;
        const bool verbatim = (i >= tail_begin || i < body) && qi < orig.size() &&
                              c.msgs[i].role == mv.clean[qi].role && c.msgs[i].content == mv.clean[qi].content;
        c.msgs[i].content = verbatim ? orig[qi].content : escape_image_marks(c.msgs[i].content);
    }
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
    p.mask_tools = tona::env::integer("TONA_LOOKBACK_MASK_TOOLS", 1) != 0;
    s.max_sessions = context::default_max_sessions();
    if (tona::env::text("TONA_LOOKBACK_MAX_SESSIONS") != nullptr) {
        s.max_sessions = static_cast<size_t>(std::max<int64_t>(
            1, tona::env::integer("TONA_LOOKBACK_MAX_SESSIONS", static_cast<int64_t>(s.max_sessions))));
    }
    s.step_tokens = static_cast<size_t>(std::max<int64_t>(512, tona::env::integer("TONA_LOOKBACK_STEP_TOKENS", 6000)));
    s.idle_s = std::max(0.0, tona::env::number("TONA_LOOKBACK_IDLE_S", s.idle_s));
    s.summaries = tona::env::integer("TONA_LOOKBACK_SUMMARIES", 1) != 0;
    if (tona::env::text("TONA_LOOKBACK_PERSIST") != nullptr) {
        s.persist = tona::env::integer("TONA_LOOKBACK_PERSIST", 1) != 0;
    } else {
        s.persist = !deterministic;
    }
    if (const char* dir = tona::env::text("TONA_LOOKBACK_CACHE_DIR")) s.cache_dir = dir;
    return s;
}

uint64_t tenant_hash_for_request(const httplib::Request& req, std::string_view user_id) {
    const std::string api_token = extract_auth_credential(req);
    const std::string trimmed_user = trim_ascii(user_id);
    return hash_tenant_identity(api_token, trimmed_user);
}

context::SessionScope session_scope_from_request(const httplib::Request& req, const json& body, bool openai_format) {
    context::SessionScope scope;
    scope.tenant_hash = tenant_hash_for_request(req, extract_user_id(body, openai_format));

    std::string session = trim_ascii(extract_session_header(req));
    if (session.empty() && openai_format && body.is_object() && body.contains("prompt_cache_key") &&
        body["prompt_cache_key"].is_string()) {
        session = trim_ascii(body["prompt_cache_key"].get<std::string>());
    }
    const std::string agent = trim_ascii(extract_agent_header(req));
    if (!session.empty() && !agent.empty()) {
        scope.session_key = session + ":agent=" + agent;
    } else if (!session.empty()) {
        scope.session_key = std::move(session);
    } else if (!agent.empty()) {
        scope.session_key = "agent=" + agent;
    }
    return scope;
}

ContextHook::ForegroundGuard::ForegroundGuard(ContextHook* owner) : owner_(owner) {
    if (owner_) {
        {
            std::lock_guard lk(owner_->fg_mu_);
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
      th_([this] { loop(); }) {}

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
    std::lock_guard lk(fg_mu_);
    if (active_fg_ > 0) active_fg_--;
    if (active_fg_ == 0) last_fg_end_ = std::chrono::steady_clock::now();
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
    if (idle_ms < static_cast<int64_t>(set_.idle_s * 1000.0)) return false;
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

// The OpenAI route's "no limit" value must stay the one the compactor ignores
static_assert(kMaxTokensUnset == context::kMaxTokensUnset);

void ContextHook::rewrite(const ModelSlot& slot, Request& q, const context::SessionScope& scope) {
    if (!set_.enabled() || q.warm) return;
    const auto count = counter_of(slot);
    context::CompactParams params = set_.params;
    if (slot.engine && slot.engine->max_ctx() > 0) params.n_ctx = static_cast<size_t>(slot.engine->max_ctx());
    if (params.n_ctx == 0) return;
    params.reserved_output_tokens =
        tona::env::flag("TONA_DETERMINISTIC")
            ? 0
            : context::reserved_output_budget(q.thinking, q.think_budget, q.effort, q.max_tokens, params.n_ctx);

    const MultimodalView mv = prepare_context_view(q);
    const std::vector<Message>& view = mv.msgs();
    const size_t overhead = count(q.tools.dump(-1, ' ', false, json::error_handler_t::replace)) + 64;
    const context::Snapshot snap = store_.observe(view, count, scope);
    context::Compacted c = context::compact(snap, view, overhead, params, count);
    if (c.recall_changed && !c.fresh &&
        store_.set_recalled(snap.id, c.recalled, snap.hashes.size(),
                            context::prefix_hash(snap.hashes, snap.hashes.size()))) {
        recalls_++;
    }
    store_.set_shape(snap.id, c.shape);
    if (c.fresh) {
        store_.set_frozen(snap.id, c.frozen);
        compactions_++;
        digests_ += static_cast<int64_t>(c.digests);
        fprintf(stderr, "%s Lookback v2 compacted: %zu old sections, %zu kept, prompt ~%zu tokens\n", hms().c_str(),
                c.sections_old, c.sections_kept, c.prompt_tokens);
    }
    if (c.masked_tools > 0) masked_tools_ += static_cast<int64_t>(c.masked_tools);
    q.ckpt_msg = c.checkpoint_msg;
    if (!c.rewritten) return;
    restore_multimodal_messages(q.msgs, mv, snap, c);
    rewritten_++;
    q.msgs = std::move(c.msgs);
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
            {"idle_cancelled", idle_cancelled_.load()},
            {"recalls", recalls_.load()},
            {"masked_tools", masked_tools_.load()},
            {"upgraded_summaries", upgraded_summaries_.load()}};
}

void ContextHook::loop() {
    std::unique_lock lk(mu_);
    while (!quit_) {
        cv_.wait_for(lk, std::chrono::milliseconds(250));
        if (quit_ || !set_.enabled() || !set_.summaries) continue;
        lk.unlock();
        try {
            while (!quit_ && summarize_one()) {
            }
        } catch (const std::exception& e) {
            fprintf(stderr, "%s Lookback v2 idle summary failed: %s\n", hms().c_str(), e.what());
        }
        lk.lock();
    }
}

Request ContextHook::make_idle_request(std::vector<Message> msgs, int max_tokens) {
    static const std::shared_ptr<const schema::CompiledSchema> kSchema =
        schema::compile_json_schema(context::ledger_diff_json_schema());
    Request q;
    q.msgs = std::move(msgs);
    q.thinking = false;
    q.max_tokens = max_tokens;
    q.temperature = 0;
    q.response_format = ResponseFormatKind::json_schema;
    q.response_schema_name = "ledger_diff";
    q.response_schema_strict = true;
    q.response_schema = kSchema;
    return q;
}

static bool idle_preempted(const ModelSlot& slot, bool quit, int64_t idle_ms, bool cancelled) {
    const bool unload_pending = slot.lifecycle && slot.lifecycle->snapshot().unload_pending;
    return quit || idle_ms < 0 || unload_pending || cancelled;
}

bool ContextHook::run_idle_job(ModelSlot& slot, std::vector<Message> msgs, int max_tokens, std::string& out) {
    // Non-blocking lease: succeeds ONLY if already Loaded and not draining; never triggers a load (#311)
    ModelLifecycle::Lease lease;
    if (slot.lifecycle) {
        lease = slot.lifecycle->try_lease(true);
        if (!lease) return false;
    }
    if (!slot.engine || !slot.tok || !slot.chat) return false;

    const Request q = make_idle_request(std::move(msgs), max_tokens);

    auto job = std::make_shared<Job>();
    job->prompt = prompt_of(slot, q);
    configure_job(*job, q);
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
        return store_.store_summary(work->session, work->key, std::move(sm), "", set_.ledger_cap_chars);
    }

    std::string out;
    if (!run_idle_job(slot,
                      context::summary_request(work->msgs, work->ledger_listing, set_.transcript_chars, work->previous),
                      1024, out)) {
        return false;
    }

    std::string section_text;
    for (const auto& m : work->msgs) section_text += context::transcript(m, 1500);
    context::Ledger probe;
    const auto diff = probe.apply_json_diff(out, work->section_id, context::scope_of(out, work->msgs), section_text);
    sm.scope = context::scope_of(diff.section_summary, work->msgs);
    sm.model = diff.parsed_json || !diff.section_summary.empty();
    if (sm.model) {
        sm.model_id = slot_model_id(ctx_, slot);
        if (work->is_upgrade) upgraded_summaries_++;
    }
    sm.text = diff.section_summary.empty() ? context::digest(work->msgs)
                                           : diff.section_summary + "\n" + context::artifact_trail(work->msgs);
    if (!sm.model) digests_++;
    sections_summarized_++;
    return store_.store_summary(work->session, work->key, std::move(sm), out, set_.ledger_cap_chars);
}

}  // namespace tona::server
