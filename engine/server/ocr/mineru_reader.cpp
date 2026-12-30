// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/ocr/mineru_reader.h"

#include "core/registry.h"
#include "models/mineru/gpu_host.h"
#include "models/mineru/gpu_reader.h"
#include "models/mineru/mineru_model.h"
#include "models/mineru/page_reader.h"

namespace tona::server {

namespace {

// Sampling of the transformers backend that the evaluation measured (character error rate 1.0%): greedy with an
// n-gram ban of 100 and no presence or frequency penalty. HF ignores the llama.cpp-style penalties (1.0, 0.05, 0.005)
// that mineru-vl-utils sends to a llama.cpp server, so they are not used here either.
mineru::Sampling page_sampling() {
    mineru::Sampling s;
    s.temperature = 0.0f;
    s.top_k = 1;
    s.no_repeat_ngram_size = mineru::kNoRepeatNgramSize;
    return s;
}

class ModelReader final : public mineru::BlockReader {
public:
    ModelReader(std::unique_ptr<mineru::Model> model, uint64_t cache_bytes)
        : model_(std::move(model)), cache_bytes_(cache_bytes) {}

    std::string read(const mineru::Rgb& image, const std::string& prompt, int max_new_tokens) override {
        mineru::GenerateResult out = model_->generate(request(image, prompt, max_new_tokens));
        if (out.finish == mineru::FinishReason::Cancelled) throw mineru::Cancelled();
        // A answer cut at the token limit is kept: the reference run does the same with its own limit
        return std::move(out.text);
    }
    void begin_page() override { model_->begin_page(); }
    void begin_page(const std::atomic<bool>* cancel) override { model_->begin_page(cancel); }
    void begin_region(int calls_left) override { model_->begin_region(calls_left); }
    std::vector<std::string> read_many(const std::vector<Item>& items) override {
        std::vector<mineru::GenerateRequest> reqs;
        reqs.reserve(items.size());
        for (const Item& it : items) reqs.push_back(request(*it.image, it.prompt, it.max_new_tokens));
        std::vector<std::string> answers;
        for (mineru::GenerateResult& r : model_->generate_many(reqs)) {
            if (r.finish == mineru::FinishReason::Cancelled) throw mineru::Cancelled();
            answers.push_back(std::move(r.text));
        }
        return answers;
    }
    int batch_size() const override { return model_->batch_size(); }
    void set_cancel(const std::atomic<bool>* cancel) override { cancel_ = cancel; }
    uint64_t cache_bytes() const override { return cache_bytes_; }

private:
    mineru::GenerateRequest request(const mineru::Rgb& image, const std::string& prompt, int max_new_tokens) const {
        mineru::GenerateRequest req;
        req.image = {image.data.data(), image.width, image.height};
        req.prompt = prompt;
        req.max_tokens = max_new_tokens;
        req.sampling = page_sampling();
        req.cancel = cancel_;
        return req;
    }

    std::unique_ptr<mineru::Model> model_;
    uint64_t cache_bytes_;
    const std::atomic<bool>* cancel_ = nullptr;
};

}  // namespace

uint64_t kv_cache_bytes(const mineru::TextHparams& hp) {
    const uint64_t per_position = static_cast<uint64_t>(hp.n_layer) * hp.n_head_kv * hp.head_dim * 2 * sizeof(float);
    return per_position * static_cast<uint64_t>(hp.n_ctx);
}

namespace {

// What the card of the usable backend offers the reader now (null: no card, the CPU path)
std::shared_ptr<const mineru::GpuOffer> gpu_offer(std::shared_ptr<mineru::GpuHost> host) {
    const auto entry = backend::registry::pick_reader();
    if (!entry) return nullptr;
    auto offer = std::make_shared<mineru::GpuOffer>();
    offer->available = entry->available ? entry->available() : 0;
    offer->build = entry->build;
    offer->bytes = entry->bytes;
    offer->host = std::move(host);
    return offer;
}

}  // namespace

int64_t reader_lend_bytes(const std::string& models_dir) {
    const auto entry = backend::registry::pick_reader();
    const auto files = find_ocr_model(models_dir);
    if (!entry || !entry->bytes || !files) return 0;
    try {
        const Gguf text(files->text_gguf), vision(files->mmproj_gguf);
        const mineru::TextHparams th = mineru::read_text_hparams(text);
        const mineru::VisionHparams vh = mineru::read_vision_hparams(vision);
        const mineru::TextWeights tw = mineru::bind_text(text, th);
        const mineru::VisionWeights vw = mineru::bind_vision(vision, vh);
        const mineru::ReaderBuild build{
            &th, &tw, &vh, &vw, mineru::reader_limits(th, vh), mineru::GpuPlacement::Streamed, {}};
        return static_cast<int64_t>(entry->bytes(build));
    } catch (const std::exception&) {
        return 0;  // the load reports the broken file
    }
}

std::function<int64_t()> reader_room() {
    const auto entry = backend::registry::pick_reader();
    return entry ? entry->available : std::function<int64_t()>{};
}

std::unique_ptr<mineru::BlockReader> load_mineru_reader(const OcrFiles& files, std::shared_ptr<mineru::GpuHost> host) {
    mineru::LoadOptions opts;
    opts.gpu = gpu_offer(std::move(host));
    auto model = mineru::Model::load(files.text_gguf, files.mmproj_gguf, opts);  // checks both files first
    const Gguf text(files.text_gguf);
    return std::make_unique<ModelReader>(std::move(model), kv_cache_bytes(mineru::read_text_hparams(text)));
}

OcrReaderFactory default_ocr_reader_factory() {
    return [](const OcrFiles& files) { return load_mineru_reader(files); };
}

}  // namespace tona::server
