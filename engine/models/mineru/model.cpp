// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <memory>
#include <stdexcept>
#include <utility>

#include "gguf/gguf.h"
#include "models/mineru/hparams.h"
#include "models/mineru/mineru_model.h"

namespace tona::mineru {

namespace {

// Both files are opened once; the weights stay in the mappings and are read from there.
class LoadedModel final : public Model {
public:
    LoadedModel(Gguf&& text, Gguf&& vision, const LoadOptions& opts)
        : text_(std::move(text)), vision_(std::move(vision)), opts_(opts) {
        text_hp_ = read_text_hparams(text_);
        vision_hp_ = read_vision_hparams(vision_);
        check_pair(text_hp_, vision_hp_);
        text_w_ = bind_text(text_, text_hp_);
        vision_w_ = bind_vision(vision_, vision_hp_);
    }

    GenerateResult generate(const GenerateRequest&) override {
        throw std::runtime_error("MinerU: generation is not implemented yet");
    }

private:
    Gguf text_;
    Gguf vision_;
    LoadOptions opts_;
    TextHparams text_hp_;
    VisionHparams vision_hp_;
    TextWeights text_w_;
    VisionWeights vision_w_;
};

}  // namespace

std::unique_ptr<Model> Model::load(const std::string& text_gguf, const std::string& mmproj_gguf,
                                   const LoadOptions& opts) {
    return std::make_unique<LoadedModel>(Gguf(text_gguf), Gguf(mmproj_gguf), opts);
}

}  // namespace tona::mineru
