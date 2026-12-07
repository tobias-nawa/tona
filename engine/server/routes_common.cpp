// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <utility>

#include "models/chat/chat_tokens.h"
#include "server/http_util.h"
#include "server/prompt_images.h"
#include "server/server_context.h"

namespace tona::server {

namespace {

const VisionSetup* setup_of(const ModelSlot& slot) { return slot.tower ? &slot.vision_setup : nullptr; }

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
    return encode_prompt(*slot.tok, request_pieces(*slot.chat, q), q, setup_of(slot)).ids;
}

void fill_prompt(const ModelSlot& slot, const Request& q, Job& job) {
    PromptIds p = encode_prompt(*slot.tok, request_pieces(*slot.chat, q), q, setup_of(slot));
    if (!p.spans.empty() && !slot.vision_encoder) throw ImageEncoderMissing();
    job.prompt = std::move(p.ids), job.spans = std::move(p.spans), job.images = q.images;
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
    res.set_content(body.dump(), "application/json");
}

std::string peek_request_model(const std::string& body) {
    const json j = json::parse(body, nullptr, false);
    if (j.is_object() && j.contains("model") && j["model"].is_string()) return j["model"].get<std::string>();
    return {};
}

ModelSlot* resolve_request_slot(ServerContext& ctx, const std::string& req_body, httplib::Response& res,
                                bool openai_format) {
    const std::string requested = peek_request_model(req_body);
    if (ModelSlot* slot = ctx.pool.resolve(requested)) return slot;
    const std::string msg = "model not found: " + requested;
    if (openai_format)
        send_error(res, 404, {{"error", {{"message", msg}, {"type", "invalid_request_error"}}}});
    else
        send_error(res, 404, anthropic_error("not_found_error", msg));
    return nullptr;
}

std::shared_ptr<ModelLifecycle::Lease> acquire_request_lease(ServerContext& ctx, ModelSlot& slot,
                                                             httplib::Response& res, bool openai_format) {
    if (!slot.lifecycle) return std::make_shared<ModelLifecycle::Lease>();
    return finish_lease(ctx.pool.acquire_lease(slot), res, openai_format);
}

std::shared_ptr<ModelLifecycle::Lease> acquire_request_lease(ModelSlot& slot, httplib::Response& res,
                                                             bool openai_format) {
    if (!slot.lifecycle) return std::make_shared<ModelLifecycle::Lease>();
    return finish_lease(slot.lifecycle->acquire_lease(true, true), res, openai_format);
}

CodingActivity::Guard::Guard(CodingActivity* owner, std::string model) : owner_(owner), model_(std::move(model)) {}

CodingActivity::Guard::Guard(Guard&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      model_(std::move(other.model_)),
      tool_use_(std::exchange(other.tool_use_, false)) {}

CodingActivity::Guard& CodingActivity::Guard::operator=(Guard&& other) noexcept {
    if (this != &other) {
        release();
        owner_ = std::exchange(other.owner_, nullptr);
        model_ = std::move(other.model_);
        tool_use_ = std::exchange(other.tool_use_, false);
    }
    return *this;
}

CodingActivity::Guard::~Guard() { release(); }

void CodingActivity::Guard::release() {
    if (CodingActivity* o = std::exchange(owner_, nullptr)) o->leave(model_, tool_use_);
}

CodingActivity::Guard CodingActivity::enter(std::string model) {
    {
        std::lock_guard lk(mu_);
        active_requests_++;
        model_ = model;
    }
    return {this, std::move(model)};
}

void CodingActivity::leave(const std::string& model, bool tool_use) {
    std::lock_guard lk(mu_);
    active_requests_--;
    if (tool_use) {
        cooldown_until_ = Clock::now() + cooldown_;
        model_ = model;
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

void CodingActivity::set_cooldown(std::chrono::milliseconds cooldown) {
    std::lock_guard lk(mu_);
    cooldown_ = cooldown;
}

bool is_coding_agent_request(const httplib::Request& req) {
    return !req.get_header_value("X-Tona-Project").empty() || !req.get_header_value("x-claude-code-session-id").empty();
}

namespace {

size_t load_and_register_catalog(ServerContext& ctx, const std::string& primary_path,
                                 const std::function<void(ModelSlot&, bool)>& attach_fn) {
    std::vector<ModelCatalogEntry> entries;
    if (!ctx.opt.models_catalog_path.empty())
        entries = load_model_catalog_file(ctx.opt.models_catalog_path);
    else if (!ctx.opt.models_dir.empty())
        entries = scan_models_dir(ctx.opt.models_dir);
    return register_catalog_entries(ctx.pool, entries, primary_path, [&](ModelSlot& s) { attach_fn(s, true); });
}

}  // namespace

void setup_server_pool(ServerContext& ctx, const std::string& model_path,
                       const std::function<void(ModelSlot&, bool)>& attach_fn) {
    const ServerOptions& opt = ctx.opt;
    ModelSlot& primary = ctx.active();
    primary.spec.model_path = model_path;
    primary.spec.mmproj_path = opt.mmproj_path;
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

}  // namespace tona::server
