// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <set>
#include <utility>

#include "models/chat/chat_tokens.h"
#include "server/api_internal.h"
#include "server/cache/stop_save_server.h"
#include "server/http_util.h"
#include "server/prompt_images.h"
#include "server/schema/json_schema.h"
#include "server/server_context.h"
#include "server/system_status.h"

namespace tona::server {

namespace {

const VisionSetup* setup_of(const ModelSlot& slot) { return slot.tower ? &slot.vision_setup : nullptr; }

// Leaves headroom above max_ctx so normal context-length overflows still report the exact OpenAI/Anthropic token count,
// while bounding peak prompt-id memory against amplification inputs and oversized /v1/messages/count_tokens requests.
size_t prompt_token_limit(const ModelSlot& slot, bool for_count) {
    if (for_count || !slot.engine || slot.engine->max_ctx() <= 0) return kMaxPromptTokens;
    const size_t ctx = static_cast<size_t>(slot.engine->max_ctx());
    return std::min(kMaxPromptTokens, std::max(ctx * 2, ctx + size_t(16384)));
}

std::shared_ptr<ModelLifecycle::Lease> finish_lease(ModelLifecycle::LeaseResult got, httplib::Response& res,
                                                    bool openai_format) {
    if (got) return std::make_shared<ModelLifecycle::Lease>(std::move(got.lease));
    res.set_header("Retry-After", "5");
    const std::string msg =
        got.error.empty() ? std::string("tona-server is ") + model_state_name(got.state) : got.error;
    if (openai_format)
        send_error(res, 503, {{"error", {{"message", msg}, {"type", "server_error"}}}});
    else
        send_error(res, 503, anthropic_error("overloaded_error", msg));
    return nullptr;
}

}  // namespace

std::vector<int32_t> prompt_of(const ModelSlot& slot, const Request& q) {
    return encode_prompt(*slot.tok, request_pieces(*slot.chat, q), q, setup_of(slot), prompt_token_limit(slot, true))
        .ids;
}

namespace {

// Token position where message q.ckpt_msg starts to matter: the prompt is encoded again with that message replaced
// and the first token that differs is where a later change of the message would leave the cached state. 0 when the
// message holds an image or the hint is not usable.
size_t checkpoint_position(const ModelSlot& slot, const Request& q, const std::vector<int32_t>& ids) {
    if (q.ckpt_msg == 0 || q.ckpt_msg >= q.msgs.size() || !q.images.empty()) return 0;
    try {
        Request probe = q;
        probe.msgs[q.ckpt_msg].content = "\x01";
        const PromptIds other = encode_prompt(*slot.tok, request_pieces(*slot.chat, probe), probe, setup_of(slot),
                                              prompt_token_limit(slot, false));
        return static_cast<size_t>(std::mismatch(ids.begin(), ids.end(), other.ids.begin(), other.ids.end()).first -
                                   ids.begin());
    } catch (const std::exception&) {
        return 0;
    }
}

}  // namespace

void fill_prompt(const ModelSlot& slot, const Request& q, Job& job) {
    PromptIds p =
        encode_prompt(*slot.tok, request_pieces(*slot.chat, q), q, setup_of(slot), prompt_token_limit(slot, false));
    if (!p.spans.empty() && !slot.vision_encoder) throw ImageEncoderMissing();
    job.ckpt_at = checkpoint_position(slot, q, p.ids);
    job.prompt = std::move(p.ids), job.spans = std::move(p.spans), job.images = q.images;
}

namespace {

// Client text in a log line or a header: printable ASCII, at most max bytes
std::string ascii_safe(std::string s, size_t max) {
    if (s.size() > max) s.resize(max);
    for (char& c : s)
        if (static_cast<unsigned char>(c) < 0x20 || static_cast<unsigned char>(c) >= 0x7f) c = '?';
    return s;
}

// Once per client and field: the same agent sends the same fields with every request
void log_ignored_field(const std::string& client, const std::string& field) {
    static std::mutex mu;
    static std::set<std::string> seen;
    constexpr size_t kMaxSeen = 1024;
    const std::scoped_lock lock(mu);
    if (seen.size() >= kMaxSeen || !seen.insert(client + '\n' + field).second) return;
    std::fprintf(stderr, "tona-server: request field '%s' from client '%s' is accepted and has no effect\n",
                 field.c_str(), client.c_str());
}

std::string client_of(const httplib::Request& req) {
    const std::string ua = ascii_safe(req.get_header_value("User-Agent"), 64);
    return ua.empty() ? "unknown" : ua;
}

}  // namespace

void check_request_fields(const ModelSlot& slot, const Request& q) {
    if (slot.tok) check_logit_bias(q, slot.tok->n_vocab());
}

void note_ignored_fields(const httplib::Request& req, httplib::Response& res, const json& body, bool openai) {
    const std::vector<std::string> fields = ignored_fields_of(body, openai);
    if (fields.empty()) return;
    std::string list;
    const std::string client = client_of(req);
    for (const std::string& f : fields) {
        const std::string name = ascii_safe(f, 64);  // client text: into a log line and a header
        log_ignored_field(client, name);
        if (list.size() < 512) list += (list.empty() ? "" : ", ") + name;
    }
    res.set_header("X-Tona-Ignored-Fields", list);
}

json vision_json(const ModelSlot& slot) {
    if (!slot.tower) return {{"loaded", false}};
    const auto& d = slot.tower->dims();
    return {
        {"loaded", true},
        {"encoder", slot.vision_encoder},
        {"positions", "mrope"},  // image rows take (t, h, w) positions, the text after them continues at the maximum
        {"tokens_max", slot.vision_setup.budget.max_tokens},
        {"tokens_limit", slot.vision_setup.hard_max_tokens},
        {"tower_mb", slot.tower->weight_bytes() / 1e6},
        {"patch", d.patch},
        {"formats", json::array({"png", "jpeg", "gif"})}};
}

std::string slot_model_id(const ServerContext& ctx, const ModelSlot& slot) {
    if (ctx.audio_only) return {};
    const SlotIdentity ident = ctx.pool.identity_of(slot);
    return (ident.id.empty() || ident.id == "default") ? model_id() : ident.id;
}

json warm_json(const Job& j) {
    return {{"done", j.warm_done},
            {"total", j.prompt.size()},
            {"checkpoint", j.info.ckpt},
            {"interrupted", j.info.aborted}};
}

void send_error(httplib::Response& res, int status, const json& body) {
    res.status = status;
    res.set_content(body.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

void send_payload_too_large(httplib::Response& res, bool openai_format) {
    const std::string msg = "request body exceeds the maximum allowed size";
    if (openai_format) {
        send_error(res, 413,
                   {{"error", {{"message", msg}, {"type", "invalid_request_error"}, {"code", "payload_too_large"}}}});
        return;
    }
    send_error(res, 413, anthropic_error("invalid_request_error", msg));
}

namespace {

void send_bad_request(httplib::Response& res, bool openai_format, const std::string& msg) {
    if (openai_format) {
        send_error(res, 400, {{"error", {{"message", msg}, {"type", "invalid_request_error"}}}});
        return;
    }
    send_error(res, 400, anthropic_error("invalid_request_error", msg));
}

bool read_bounded_body(const httplib::ContentReader& reader, size_t limit, std::string& body, bool& too_large) {
    return reader([&](const char* data, size_t len) {
        if (len > limit || body.size() > limit - len) {
            too_large = true;
            return false;
        }
        body.append(data, len);
        return true;
    });
}

}  // namespace

void register_json_post(ServerContext& ctx, const std::string& pattern, bool openai_format,
                        std::function<void(const httplib::Request&, httplib::Response&)> handler) {
    ctx.svr.Post(
        pattern, [&ctx, openai_format, fn = std::move(handler)](const httplib::Request& req, httplib::Response& res,
                                                                const httplib::ContentReader& reader) {
            if (req.is_multipart_form_data())
                return send_bad_request(res, openai_format, "multipart/form-data is not supported on this endpoint");
            std::string body;
            bool too_large = false;
            const bool ok = read_bounded_body(reader, ctx.opt.max_json_body_bytes, body, too_large);
            if (too_large || res.status == 413) return send_payload_too_large(res, openai_format);
            if (!ok) {
                if (res.status < 400) res.status = 400;
                return;
            }
            if (!schema::check_json_depth(body))
                return send_bad_request(res, openai_format, "JSON nesting exceeds maximum allowed depth");
            httplib::Request copy = req;
            copy.body = std::move(body);
            fn(copy, res);
        });
}

std::string peek_request_model(const json& j) {
    if (j.is_object() && j.contains("model") && j["model"].is_string()) return j["model"].get<std::string>();
    return {};
}

std::string peek_request_model(const std::string& body) {
    return peek_request_model(json::parse(body, nullptr, false));
}

std::shared_ptr<ModelSlot> resolve_request_slot(ServerContext& ctx, const json& body, httplib::Response& res,
                                                bool openai_format) {
    const std::string requested = peek_request_model(body);
    if (auto slot = ctx.pool.resolve(requested)) return slot;
    const std::string msg = "model not found: " + requested;
    if (openai_format)
        send_error(res, 404, {{"error", {{"message", msg}, {"type", "invalid_request_error"}}}});
    else
        send_error(res, 404, anthropic_error("not_found_error", msg));
    return nullptr;
}

std::shared_ptr<ModelSlot> resolve_request_slot(ServerContext& ctx, const std::string& req_body, httplib::Response& res,
                                                bool openai_format) {
    return resolve_request_slot(ctx, json::parse(req_body, nullptr, false), res, openai_format);
}

std::shared_ptr<ModelLifecycle::Lease> acquire_request_lease(ServerContext& ctx, const std::shared_ptr<ModelSlot>& slot,
                                                             httplib::Response& res, bool openai_format) {
    if (!slot)
        return finish_lease({ModelLifecycle::Lease{}, ModelState::Exiting, "model was removed"}, res, openai_format);
    if (!slot->lifecycle) return std::make_shared<ModelLifecycle::Lease>();
    return finish_lease(ctx.pool.acquire_lease(slot, !ctx.scheduler.co_resident()), res, openai_format);
}

std::shared_ptr<ModelLifecycle::Lease> acquire_request_lease(ModelSlot& slot, httplib::Response& res,
                                                             bool openai_format) {
    if (!slot.lifecycle) return std::make_shared<ModelLifecycle::Lease>();
    return finish_lease(slot.lifecycle->acquire_lease(true, true), res, openai_format);
}

CodingActivity::Guard::Guard(CodingActivity* owner, std::string model, std::string project)
    : owner_(owner), model_(std::move(model)), project_(std::move(project)) {}

CodingActivity::Guard::Guard(Guard&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      model_(std::move(other.model_)),
      project_(std::move(other.project_)),
      tool_use_(std::exchange(other.tool_use_, false)) {}

CodingActivity::Guard& CodingActivity::Guard::operator=(Guard&& other) noexcept {
    if (this != &other) {
        release();
        owner_ = std::exchange(other.owner_, nullptr);
        model_ = std::move(other.model_);
        project_ = std::move(other.project_);
        tool_use_ = std::exchange(other.tool_use_, false);
    }
    return *this;
}

CodingActivity::Guard::~Guard() { release(); }

void CodingActivity::Guard::release() {
    if (CodingActivity* o = std::exchange(owner_, nullptr)) o->leave(model_, project_, tool_use_);
}

CodingActivity::Guard CodingActivity::enter(std::string model, std::string project) {
    model = sanitize_utf8(model);
    project = sanitize_utf8(project);
    {
        std::lock_guard lk(mu_);
        active_requests_++;
        model_ = model;
        if (!project.empty()) project_ = project;
    }
    return {this, std::move(model), std::move(project)};
}

void CodingActivity::leave(const std::string& model, const std::string& project, bool tool_use) {
    std::lock_guard lk(mu_);
    active_requests_--;
    if (tool_use) {
        cooldown_until_ = Clock::now() + cooldown_;
        model_ = model;
        if (!project.empty()) project_ = project;
    } else if (active_requests_ == 0) {
        cooldown_until_ = {};
    }
}

bool CodingActivity::active() const {
    std::lock_guard lk(mu_);
    return active_requests_ > 0 || Clock::now() < cooldown_until_;
}

std::string CodingActivity::model() const {
    std::lock_guard lk(mu_);
    return (active_requests_ > 0 || Clock::now() < cooldown_until_) ? model_ : std::string{};
}

std::string CodingActivity::project() const {
    std::lock_guard lk(mu_);
    return (active_requests_ > 0 || Clock::now() < cooldown_until_) ? project_ : std::string{};
}

int64_t CodingActivity::retry_after_ms() const {
    std::lock_guard lk(mu_);
    const auto now = Clock::now();
    if (now < cooldown_until_) {
        return std::max<int64_t>(1,
                                 std::chrono::duration_cast<std::chrono::milliseconds>(cooldown_until_ - now).count());
    }
    if (active_requests_ > 0) return std::max<int64_t>(1000, cooldown_.count());
    return 0;
}

void CodingActivity::set_cooldown(std::chrono::milliseconds cooldown) {
    std::lock_guard lk(mu_);
    cooldown_ = cooldown;
}

bool is_coding_agent_request(const httplib::Request& req) {
    return !req.get_header_value("X-Tona-Project").empty() || !req.get_header_value("x-claude-code-session-id").empty();
}

bool is_app_request(const httplib::Request& req) { return req.get_header_value("X-Tona-Client") == "app"; }

bool is_force_request(const httplib::Request& req) {
    const std::string f = req.get_header_value("X-Tona-Force");
    return f == "1" || f == "true";
}

bool peek_request_stream(const json& j) {
    return j.is_object() && j.contains("stream") && j["stream"].is_boolean() && j["stream"].get<bool>();
}

bool peek_request_stream(const std::string& req_body) {
    return peek_request_stream(json::parse(req_body, nullptr, false));
}

bool check_app_scheduler_guard(ServerContext& ctx, const httplib::Request& req, httplib::Response& res,
                               bool openai_format) {
    if (!is_app_request(req) || !ctx.scheduler.should_block_app(ctx.coding.active(), is_force_request(req)))
        return true;
    const std::string cm = ctx.coding.model();
    const std::string proj = ctx.coding.project();
    const auto active_slot = ctx.active();
    constexpr const char* kMessage = "Coding agent is active. Answering here unloads the coding model.";
    json details = {{"coding_active", true},
                    {"coding_model", cm.empty() ? slot_model_id(ctx, *active_slot) : cm},
                    {"retry_after_ms", ctx.coding.retry_after_ms()}};
    if (!proj.empty()) details["coding_project"] = proj;
    res.set_header("X-Tona-Error-Code", "coding_active");
    json err = {
        {"type", "conflict_error"}, {"code", "coding_active"}, {"message", kMessage}, {"details", std::move(details)}};
    const json body =
        openai_format ? json{{"error", std::move(err)}} : json{{"type", "error"}, {"error", std::move(err)}};
    send_error(res, 409, body);
    return false;
}

namespace {

#if __cplusplus >= 202302L
bool has_sub(std::string_view s, std::string_view sub) { return s.contains(sub); }
#else
bool has_sub(std::string_view s, std::string_view sub) { return s.find(sub) != std::string_view::npos; }
#endif

int64_t model_disk_bytes(const std::string& model_path) {
    if (model_path.empty()) return 0;
    std::error_code ec;
    const std::filesystem::path p(model_path);
    if (!std::filesystem::is_regular_file(p, ec)) return 0;
    int64_t total = 0;
    const std::string name = p.filename().string();
    if (has_sub(name, "-00001-of-")) {
        for (const auto& e : std::filesystem::directory_iterator(p.parent_path(), ec)) {
            if (!e.is_regular_file(ec)) continue;
            const std::string fn = e.path().filename().string();
            if (fn.ends_with(".gguf") && !fn.starts_with("mmproj")) total += static_cast<int64_t>(e.file_size(ec));
        }
    } else {
        total = static_cast<int64_t>(std::filesystem::file_size(p, ec));
    }
    return total;
}

ModelFootprint estimate_slot_footprint_for_path(const ModelSlot& slot, const std::string& model_path, bool unified) {
    const auto lease = slot.lifecycle ? slot.lifecycle->try_lease() : ModelLifecycle::Lease{};
    const bool loaded = !slot.lifecycle || static_cast<bool>(lease);
    if (loaded && slot.backend) {
        const auto& info = slot.backend->info();
        const int64_t vram = static_cast<int64_t>(info.vram_bytes);
        const int64_t ram = static_cast<int64_t>(info.pinned_bytes + (info.kv_host ? info.kv_bytes : 0));
        return {vram, ram};
    }
    const int64_t disk = model_disk_bytes(model_path);
    if (disk <= 0) return {};
    // 15% overhead covers runtime scratch buffers and default KV cache allocation.
    const int64_t est = disk + disk * 15 / 100;
    return unified ? ModelFootprint{0, est} : ModelFootprint{est, est / 4};
}

}  // namespace

ModelFootprint estimate_slot_footprint(const ModelSlot& slot, bool unified) {
    return estimate_slot_footprint_for_path(slot, slot.spec.model_path, unified);
}

void refresh_scheduler_co_residency(ServerContext& ctx) {
    const std::vector<std::shared_ptr<ModelSlot>> slots = ctx.pool.all();
    if (slots.size() < 2) {
        ctx.scheduler.set_co_resident(false);
        return;
    }
    const HardwareBudget hw = hardware_budget_from_status(system_status());
    std::vector<ModelFootprint> footprints;
    footprints.reserve(slots.size());
    for (const auto& slot : slots) {
        const ModelSlotSpec spec = ctx.pool.spec_of(*slot);
        footprints.push_back(estimate_slot_footprint_for_path(*slot, spec.model_path, hw.unified));
    }
    ctx.scheduler.update_co_residency(hw, footprints);
}

namespace {

size_t load_and_register_catalog(ServerContext& ctx, const std::string& primary_path,
                                 const std::function<void(ModelSlot&, bool)>& attach_fn) {
    std::vector<ModelCatalogEntry> entries;
    if (!ctx.opt.models_catalog_path.empty()) {
        std::string err;
        entries = load_model_catalog_file(ctx.opt.models_catalog_path, &err);
        if (!err.empty()) std::fprintf(stderr, "tona-server: %s\n", err.c_str());
    } else if (!ctx.opt.models_dir.empty()) {
        entries = scan_models_dir(ctx.opt.models_dir);
    }
    return register_catalog_entries(ctx.pool, entries, primary_path, [&](ModelSlot& s) { attach_fn(s, true); });
}

}  // namespace

void setup_server_pool(ServerContext& ctx, const std::string& model_path,
                       const std::function<void(ModelSlot&, bool)>& attach_fn) {
    const ServerOptions& opt = ctx.opt;
    auto primary_ptr = ctx.active();
    ModelSlot& primary = *primary_ptr;
    primary.spec.model_path = model_path;
    primary.spec.mmproj_path = opt.mmproj_path;
    if (primary.spec.profile_path.empty()) primary.spec.profile_path = opt.profile_path;
    primary.spec.n_ctx = opt.ctx;
    if (!opt.dflash_path.empty()) {
        primary.spec.drafter_flag = "--dflash";
        primary.spec.drafter_path = opt.dflash_path;
    } else if (!opt.mtp_path.empty()) {
        primary.spec.drafter_flag = "--mtp";
        primary.spec.drafter_path = opt.mtp_path;
    }
    if (attach_fn) attach_fn(primary, opt.lazy_load);
    if (!opt.models_catalog_path.empty() || !opt.models_dir.empty()) {
        load_and_register_catalog(ctx, model_path, attach_fn);
        ctx.refresh_models = [&ctx, model_path, attach_fn] {
            return load_and_register_catalog(ctx, model_path, attach_fn);
        };
    }
}

void stop_server(ServerContext& ctx) {
    begin_stop(ctx);
    ctx.ocr_stop.store(true, std::memory_order_release);
    if (ctx.context) ctx.context->cancel_background();
    ctx.scheduler.shutdown();
    ctx.svr.stop();
}

void shutdown_server(ServerContext& ctx) {
    begin_stop(ctx);
    ctx.context.reset();
    ctx.scheduler.shutdown();
    ctx.pool.shutdown_all();
    for (const auto& slot : ctx.pool.all()) save_conversations_on_stop(ctx, *slot);
}

}  // namespace tona::server
