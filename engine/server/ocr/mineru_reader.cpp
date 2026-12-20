// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/ocr/mineru_reader.h"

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
    explicit ModelReader(std::unique_ptr<mineru::Model> model) : model_(std::move(model)) {}

    std::string read(const mineru::Rgb& image, const std::string& prompt, int max_new_tokens) override {
        mineru::GenerateRequest req;
        req.image = {image.data.data(), image.width, image.height};
        req.prompt = prompt;
        req.max_tokens = max_new_tokens;
        req.sampling = page_sampling();
        req.cancel = cancel_;
        mineru::GenerateResult out = model_->generate(req);
        if (out.finish == mineru::FinishReason::Cancelled) throw mineru::Cancelled();
        // A answer cut at the token limit is kept: the reference run does the same with its own limit
        return std::move(out.text);
    }
    void set_cancel(const std::atomic<bool>* cancel) override { cancel_ = cancel; }

private:
    std::unique_ptr<mineru::Model> model_;
    const std::atomic<bool>* cancel_ = nullptr;
};

}  // namespace

std::unique_ptr<mineru::BlockReader> load_mineru_reader(const OcrFiles& files) {
    return std::make_unique<ModelReader>(mineru::Model::load(files.text_gguf, files.mmproj_gguf));
}

OcrReaderFactory default_ocr_reader_factory() {
    return [](const OcrFiles& files) { return load_mineru_reader(files); };
}

}  // namespace tona::server
