#include "models/chat/chat_tokens.h"
#include "server/http_util.h"
#include "server/prompt_images.h"
#include "server/server_context.h"

namespace tona::server {

namespace {

const VisionSetup* setup_of(const ServerContext& ctx) { return ctx.tower ? &ctx.vision_setup : nullptr; }

}  // namespace

std::vector<int32_t> prompt_of(const ServerContext& ctx, const Request& q) {
    return encode_prompt(*ctx.tok, request_pieces(*ctx.chat, q), q, setup_of(ctx)).ids;
}

void fill_prompt(const ServerContext& ctx, const Request& q, Job& job) {
    PromptIds p = encode_prompt(*ctx.tok, request_pieces(*ctx.chat, q), q, setup_of(ctx));
    if (!p.spans.empty() && !ctx.vision_encoder) throw ImageEncoderMissing();
    job.prompt = std::move(p.ids), job.spans = std::move(p.spans), job.images = q.images;
}

json vision_json(const ServerContext& ctx) {
    if (!ctx.tower) return {{"loaded", false}};
    const auto& d = ctx.tower->dims();
    return {
        {"loaded", true},
        {"encoder", ctx.vision_encoder},
        {"positions", "mrope"},  // image rows take (t, h, w) positions, the text after them continues at the maximum
        {"tokens_max", ctx.vision_setup.budget.max_tokens},
        {"tokens_limit", ctx.vision_setup.hard_max_tokens},
        {"tower_mb", ctx.tower->weight_bytes() / 1e6},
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

std::shared_ptr<ModelLifecycle::Lease> acquire_request_lease(ServerContext& ctx, httplib::Response& res,
                                                             bool openai_format) {
    if (!ctx.lifecycle) return std::make_shared<ModelLifecycle::Lease>();
    auto got = ctx.lifecycle->acquire_lease(true, true);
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
