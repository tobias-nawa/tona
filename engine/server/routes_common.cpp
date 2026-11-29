#include "server/chat_tokens.h"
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
    return {{"loaded", true},
            {"encoder", ctx.vision_encoder},
            {"positions",
             "sequential"},  // image rows take consecutive 1D positions; M-RoPE is not wired into the GPU kernels yet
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

}  // namespace tona::server
