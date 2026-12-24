// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The batched generation loop: the same steps as run_generate for every sequence, the engine called once per step for
// all of them.
#include <algorithm>
#include <memory>
#include <stdexcept>

#include "models/mineru/generate.h"
#include "models/mineru/sampler.h"

namespace tona::mineru {

namespace {

// One request of a group while it runs
struct Seq {
    const GenerateRequest* req = nullptr;
    Prompt prompt;
    std::vector<float> image;
    std::unique_ptr<Sampler> sampler;
    GenerateResult res;
    std::vector<float> emb;     // the prompt rows, then the row of the token of the step
    std::vector<float> logits;  // copy of the last logits, edited by the sampler
    Pos3 next_pos;
    int budget = 0, pos = 0, step = 0;
    bool live = false;
};

class Group {
public:
    Group(const GenerateContext& ctx, const std::vector<GenerateRequest>& reqs, size_t first, size_t count)
        : ctx_(ctx), seqs_(count) {
        for (size_t i = 0; i < count; ++i) seqs_[i].req = &reqs[first + i];
    }

    // Results in request order
    std::vector<GenerateResult> run() {
        if (!encode()) return finish_cancelled();
        build_prompts();
        prefill();
        while (step()) {
        }
        std::vector<GenerateResult> out;
        for (Seq& s : seqs_) out.push_back(std::move(s.res));
        return out;
    }

private:
    bool any_cancelled() const {
        return std::any_of(seqs_.begin(), seqs_.end(), [](const Seq& s) { return cancelled(*s.req); });
    }

    // False when a cancel flag stopped the images; the group then returns Cancelled results like run_generate
    bool encode() {
        std::vector<PreparedImage> prepared;
        std::vector<size_t> owner;
        for (size_t i = 0; i < seqs_.size(); ++i) {
            const GenerateRequest& r = *seqs_[i].req;
            if (r.max_tokens <= 0) throw std::runtime_error("MinerU: max_tokens must be positive");
            if (!r.image.data) continue;
            prepared.push_back(prepare_image(r.image, ctx_.vision));
            owner.push_back(i);
        }
        if (prepared.empty()) return true;
        std::vector<const PreparedImage*> ptrs;
        for (const PreparedImage& p : prepared) ptrs.push_back(&p);
        std::vector<std::vector<float>> rows = ctx_.engine.encode_images(ptrs, seqs_[0].req->cancel);
        if (any_cancelled()) return false;
        for (size_t k = 0; k < owner.size(); ++k) seqs_[owner[k]].image = std::move(rows[k]);
        grids_ = std::move(prepared);
        grid_owner_ = std::move(owner);
        return true;
    }

    std::vector<GenerateResult> finish_cancelled() {
        std::vector<GenerateResult> out(seqs_.size());
        for (GenerateResult& r : out) r.finish = FinishReason::Cancelled;
        return out;
    }

    void build_prompts() {
        std::vector<int> mh(seqs_.size(), 0), mw(seqs_.size(), 0);
        for (size_t k = 0; k < grid_owner_.size(); ++k) {
            mh[grid_owner_[k]] = grids_[k].grid_h / ctx_.vision.merge;
            mw[grid_owner_[k]] = grids_[k].grid_w / ctx_.vision.merge;
        }
        for (size_t i = 0; i < seqs_.size(); ++i) {
            Seq& s = seqs_[i];
            s.prompt = build_prompt(ctx_.tokenizer, ctx_.special, s.req->system_prompt, s.req->prompt, mh[i], mw[i]);
            s.res.prompt_tokens = static_cast<int>(s.prompt.ids.size());
            s.res.image_tokens = s.prompt.image_tokens;
            if (s.res.prompt_tokens >= ctx_.engine.context_length()) {
                throw std::runtime_error("MinerU: the prompt has " + std::to_string(s.res.prompt_tokens) +
                                         " tokens, more than the context of " +
                                         std::to_string(ctx_.engine.context_length()));
            }
            s.budget = std::min(s.req->max_tokens, ctx_.engine.context_length() - s.res.prompt_tokens);
            s.emb = prompt_embeddings(ctx_, s.prompt, s.image);
            s.sampler = std::make_unique<Sampler>(s.req->sampling, s.prompt.ids);
            s.pos = s.prompt.next_pos;
            s.res.finish = FinishReason::Length;
            s.live = true;
        }
    }

    void prefill() {
        ctx_.engine.reset_seqs(static_cast<int>(seqs_.size()));
        std::vector<SeqChunk> chunks;
        for (size_t i = 0; i < seqs_.size(); ++i) {
            chunks.push_back(
                {static_cast<int>(i), seqs_[i].res.prompt_tokens, seqs_[i].emb.data(), seqs_[i].prompt.pos.data()});
        }
        take_logits(chunks, ctx_.engine.forward_seqs(chunks));
    }

    void take_logits(const std::vector<SeqChunk>& chunks, const std::vector<const float*>& logits) {
        for (size_t k = 0; k < chunks.size(); ++k) {
            seqs_[static_cast<size_t>(chunks[k].seq)].logits.assign(logits[k], logits[k] + vocab(logits[k]));
        }
    }

    size_t vocab(const float*) const { return ctx_.engine.n_vocab(); }

    // One token for every live sequence; false when none is left
    bool step() {
        std::vector<SeqChunk> chunks;
        for (size_t i = 0; i < seqs_.size(); ++i) {
            Seq& s = seqs_[i];
            if (!s.live) continue;
            if (!advance(s)) continue;
            chunks.push_back({static_cast<int>(i), 1, s.emb.data(), &s.next_pos});
        }
        if (chunks.empty()) return false;
        take_logits(chunks, ctx_.engine.forward_seqs(chunks));
        return true;
    }

    // Samples the next token of a sequence. True when it goes on: its row and position are ready for the next pass
    bool advance(Seq& s) {
        if (cancelled(*s.req)) {
            s.res.finish = FinishReason::Cancelled;
            s.live = false;
            return false;
        }
        const int32_t tok = s.sampler->next(s.logits);
        if (is_stop(ctx_.special, tok)) {
            s.res.finish = FinishReason::Stop;
            s.live = false;
            return false;
        }
        const std::string piece = ctx_.tokenizer.decode(tok, true);
        s.res.text += piece;
        ++s.res.new_tokens;
        if (s.req->on_text && !piece.empty()) s.req->on_text(piece);
        if (++s.step == s.budget) {
            s.live = false;
            return false;
        }
        s.emb.resize(static_cast<size_t>(ctx_.n_embd));
        ctx_.engine.embed(tok, s.emb.data());
        s.next_pos = {s.pos, s.pos, s.pos};
        ++s.pos;
        return true;
    }

    const GenerateContext& ctx_;
    std::vector<Seq> seqs_;
    std::vector<PreparedImage> grids_;
    std::vector<size_t> grid_owner_;
};

}  // namespace

std::vector<GenerateResult> run_generate_many(const GenerateContext& ctx, const std::vector<GenerateRequest>& reqs) {
    const size_t cap = static_cast<size_t>(std::max(1, ctx.engine.max_seqs()));
    std::vector<GenerateResult> out;
    if (cap < 2 || reqs.size() < 2) {
        for (const GenerateRequest& r : reqs) out.push_back(run_generate(ctx, r));
        return out;
    }
    for (size_t first = 0; first < reqs.size(); first += cap) {
        const size_t count = std::min(cap, reqs.size() - first);
        try {
            Group g(ctx, reqs, first, count);
            for (GenerateResult& r : g.run()) out.push_back(std::move(r));
        } catch (const KvFull&) {
            // The group did not fit the shared cache: one request at a time, each with all of it
            for (size_t i = 0; i < count; ++i) out.push_back(run_generate(ctx, reqs[first + i]));
        }
    }
    return out;
}

}  // namespace tona::mineru
