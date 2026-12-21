// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/mineru/generate.h"

#include <algorithm>
#include <stdexcept>

#include "models/mineru/sampler.h"

namespace tona::mineru {

namespace {

bool cancelled(const GenerateRequest& req) { return req.cancel && req.cancel->load(std::memory_order_relaxed); }

bool is_stop(const SpecialTokens& sp, int32_t t) {
    return std::find(sp.stop.begin(), sp.stop.end(), t) != sp.stop.end();
}

// Embeddings of the whole prompt: token rows, the image features at the image pad tokens.
std::vector<float> prompt_embeddings(const GenerateContext& ctx, const Prompt& p, const std::vector<float>& image) {
    const size_t d = static_cast<size_t>(ctx.n_embd);
    std::vector<float> emb(p.ids.size() * d);
    for (size_t i = 0; i < p.ids.size(); ++i) ctx.engine.embed(p.ids[i], emb.data() + i * d);
    if (p.image_tokens > 0) {
        std::copy(image.begin(), image.end(),
                  emb.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(p.image_first) * d));
    }
    return emb;
}

}  // namespace

GenerateResult run_generate(const GenerateContext& ctx, const GenerateRequest& req) {
    GenerateResult res;
    if (req.max_tokens <= 0) throw std::runtime_error("MinerU: max_tokens must be positive");
    std::vector<float> image;
    int mh = 0, mw = 0;
    if (req.image.data) {
        const PreparedImage prep = prepare_image(req.image, ctx.vision);
        mh = prep.grid_h / ctx.vision.merge;
        mw = prep.grid_w / ctx.vision.merge;
        image = ctx.engine.encode_image(prep, req.cancel);
        if (cancelled(req)) {
            res.finish = FinishReason::Cancelled;
            return res;
        }
    }
    const Prompt prompt = build_prompt(ctx.tokenizer, ctx.special, req.system_prompt, req.prompt, mh, mw);
    res.prompt_tokens = static_cast<int>(prompt.ids.size());
    res.image_tokens = prompt.image_tokens;
    if (res.prompt_tokens >= ctx.engine.context_length()) {
        throw std::runtime_error("MinerU: the prompt has " + std::to_string(res.prompt_tokens) +
                                 " tokens, more than the context of " + std::to_string(ctx.engine.context_length()));
    }
    const int budget = std::min(req.max_tokens, ctx.engine.context_length() - res.prompt_tokens);

    ctx.engine.reset();
    const std::vector<float> emb = prompt_embeddings(ctx, prompt, image);
    Sampler sampler(req.sampling, prompt.ids);
    std::vector<float> logits = ctx.engine.forward(emb.data(), res.prompt_tokens, prompt.pos.data());
    std::vector<float> row(static_cast<size_t>(ctx.n_embd));
    int pos = prompt.next_pos;
    res.finish = FinishReason::Length;
    for (int step = 0; step < budget; ++step) {
        if (cancelled(req)) {
            res.finish = FinishReason::Cancelled;
            break;
        }
        const int32_t tok = sampler.next(logits);
        if (is_stop(ctx.special, tok)) {
            res.finish = FinishReason::Stop;
            break;
        }
        const std::string piece = ctx.tokenizer.decode(tok, true);
        res.text += piece;
        ++res.new_tokens;
        if (req.on_text && !piece.empty()) req.on_text(piece);
        if (step + 1 == budget) break;
        ctx.engine.embed(tok, row.data());
        const Pos3 p{pos, pos, pos};
        ++pos;
        logits = ctx.engine.forward(row.data(), 1, &p);
    }
    return res;
}

}  // namespace tona::mineru
