// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>

#include "base/env.h"
#include "gguf/gguf.h"
#include "gguf/tokenizer.h"
#include "models/mineru/fast_ops.h"
#include "models/mineru/generate.h"
#include "models/mineru/gpu_host.h"
#include "models/mineru/gpu_reader.h"
#include "models/mineru/hparams.h"
#include "models/mineru/mineru_model.h"
#include "models/mineru/oracle_engine.h"

namespace tona::mineru {

namespace {

constexpr int kMaxThreads = 8;  // the page pipeline runs next to the main model and the desktop

int resolve_threads(int requested) {
    if (requested > 0) return std::min(requested, 64);
    const int64_t env = env::integer("TONA_READER_THREADS", 0);
    if (env > 0) return static_cast<int>(std::min<int64_t>(env, 64));
    // a quarter of the logical cores is half of the physical ones on a 2-way SMT CPU
    const int quarter = std::max(1, static_cast<int>(std::thread::hardware_concurrency() / 4));
    return std::clamp(quarter, 1, kMaxThreads);
}

// Both files are opened once; the weights stay in the mappings and are read from there.
class LoadedModel final : public Model {
public:
    LoadedModel(Gguf&& text, Gguf&& vision, const LoadOptions& opts)
        : text_(std::move(text)), vision_(std::move(vision)) {
        text_hp_ = read_text_hparams(text_);
        vision_hp_ = read_vision_hparams(vision_);
        check_pair(text_hp_, vision_hp_);
        text_w_ = bind_text(text_, text_hp_);
        vision_w_ = bind_vision(vision_, vision_hp_);
        tokenizer_ = std::make_unique<Tokenizer>(text_);
        special_ = find_special_tokens(*tokenizer_);
        const int threads = resolve_threads(opts.n_threads);
        engine_ = make_oracle_engine(text_hp_, text_w_, vision_hp_, vision_w_, threads,
                                     opts.oracle ? ref::Kernels{} : fast::kernels());
        if (!opts.oracle && opts.gpu) offer_gpu(*opts.gpu);
    }

    // A failure of the GPU path drops it and reads the request again on the CPU: a page is never lost to the card
    GenerateResult generate(const GenerateRequest& req) override {
        const auto gate = req.on_text ? std::make_shared<StreamGate>(StreamGate{req.on_text}) : nullptr;
        const GenerateRequest gated = gated_request(req, gate);
        try {
            return run_generate(context(), gated);
        } catch (const GpuFailed& e) {
            drop_gpu(e);
            if (gate) gate->reset_attempt();
            return run_generate(context(), gated);
        } catch (const GpuYielded&) {
            // the card went back to a chat: the page reads on the CPU from here to its end
            if (gate) gate->reset_attempt();
            return run_generate(context(), gated);
        }
    }
    std::vector<GenerateResult> generate_many(const std::vector<GenerateRequest>& reqs) override {
        std::vector<std::shared_ptr<StreamGate>> gates;
        std::vector<GenerateRequest> gated;
        gates.reserve(reqs.size());
        gated.reserve(reqs.size());
        for (const GenerateRequest& r : reqs) {
            gates.push_back(r.on_text ? std::make_shared<StreamGate>(StreamGate{r.on_text}) : nullptr);
            gated.push_back(gated_request(r, gates.back()));
        }
        try {
            return run_generate_many(context(), gated);
        } catch (const GpuFailed& e) {
            drop_gpu(e);
            reset_gates(gates);
            return run_generate_many(context(), gated);
        } catch (const GpuYielded&) {
            // the card went back to a chat: the page reads on the CPU from here to its end
            reset_gates(gates);
            return run_generate_many(context(), gated);
        }
    }
    int batch_size() const override { return engine_->max_seqs(); }
    void begin_page() override { engine_->begin_page(); }
    void begin_page(const std::atomic<bool>* cancel) override { engine_->begin_page(cancel); }
    void begin_region(int calls_left) override { engine_->begin_region(calls_left); }

private:
    void offer_gpu(const GpuOffer& offer) {
        const ReaderLimits limits = reader_limits(text_hp_, vision_hp_);
        const ReaderBytes need = reader_bytes(text_hp_, text_w_, vision_hp_, vision_w_, limits);
        if (offer.host && offer.build && offer.bytes) return offer_leased(offer, limits);
        const GpuPlacement placement = choose_placement(need, offer.available);
        if (placement == GpuPlacement::None || !offer.build) return;
        try {
            ReaderBuild build{&text_hp_, &text_w_, &vision_hp_, &vision_w_, limits, placement, offer.arena};
            GpuParts parts = offer.build(build);
            engine_ = make_gpu_engine(std::move(engine_), std::move(parts), vision_hp_);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "MinerU: no GPU path (%s), reading on the CPU\n", e.what());
        }
    }
    // The memory comes from the engine that owns the card, per use; nothing is allocated here
    void offer_leased(const GpuOffer& offer, const ReaderLimits& limits) {
        const auto at = [this, limits](const ReaderShape& shape, const GpuArena& arena) {
            ReaderLimits l = limits;
            l.max_seqs = shape.seqs;
            // one full context at least, two when all planned sequences run
            l.kv_tokens = std::max(limits.kv_tokens / 2, limits.kv_tokens * shape.seqs / limits.max_seqs);
            return ReaderBuild{&text_hp_, &text_w_, &vision_hp_, &vision_w_, l, shape.placement, arena};
        };
        const auto build = [at, offer](const GpuArena& arena, const ReaderShape& shape) {
            return offer.build(at(shape, arena));
        };
        const auto bytes = [at, offer](const ReaderShape& shape) { return offer.bytes(at(shape, {})); };
        LeasedPlan plan{build, bytes, limits.max_seqs, static_cast<size_t>(text_hp_.n_vocab)};
        engine_ = make_leased_engine(std::move(engine_), offer.host, std::move(plan), vision_hp_);
    }
    static void reset_gates(const std::vector<std::shared_ptr<StreamGate>>& gates) {
        for (const auto& g : gates) {
            if (g) g->reset_attempt();
        }
    }
    void drop_gpu(const GpuFailed& e) {
        std::fprintf(stderr, "MinerU: the GPU path failed (%s), reading on the CPU\n", e.what());
        engine_->drop_gpu();
    }
    GenerateContext context() { return {*engine_, *tokenizer_, special_, vision_hp_, text_hp_.n_embd}; }

    Gguf text_;
    Gguf vision_;
    std::unique_ptr<Tokenizer> tokenizer_;
    TextHparams text_hp_;
    VisionHparams vision_hp_;
    TextWeights text_w_;
    VisionWeights vision_w_;
    SpecialTokens special_;
    std::unique_ptr<Engine> engine_;
};

}  // namespace

std::unique_ptr<Model> Model::load(const std::string& text_gguf, const std::string& mmproj_gguf,
                                   const LoadOptions& opts) {
    return std::make_unique<LoadedModel>(Gguf(text_gguf), Gguf(mmproj_gguf), opts);
}

}  // namespace tona::mineru
