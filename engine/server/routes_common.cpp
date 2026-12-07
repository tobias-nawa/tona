// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/chat/chat_tokens.h"
#include "server/http_util.h"
#include "server/prompt_images.h"
#include "server/server_context.h"

namespace tona::server {

namespace {

const VisionSetup* setup_of(const ModelSlot& slot) { return slot.tower ? &slot.vision_setup : nullptr; }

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

std::shared_ptr<ModelLifecycle::Lease> acquire_request_lease(ModelSlot& slot, httplib::Response& res,
                                                             bool openai_format) {
    if (!slot.lifecycle) return std::make_shared<ModelLifecycle::Lease>();
    auto got = slot.lifecycle->acquire_lease(true, true);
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

}  // namespace tona::server
