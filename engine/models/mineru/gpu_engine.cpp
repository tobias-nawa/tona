// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <utility>

#include "models/mineru/gpu_reader.h"

namespace tona::mineru {

namespace {

// The parts that run on the card, and the CPU engine for the rest. Token embeddings always come from the CPU engine
// (a row per token, read from the mapped file).
class GpuEngine final : public Engine {
public:
    GpuEngine(std::unique_ptr<Engine> cpu, GpuParts parts, const VisionHparams& vision)
        : cpu_(std::move(cpu)), parts_(std::move(parts)), vision_(vision) {}

    std::vector<float> encode_image(const PreparedImage& img, const std::atomic<bool>* cancel) override {
        if (!parts_.tower) return cpu_->encode_image(img, cancel);
        return parts_.tower->encode({tower_image(img)}, cancel);
    }
    std::vector<std::vector<float>> encode_images(const std::vector<const PreparedImage*>& imgs,
                                                  const std::atomic<bool>* cancel) override {
        if (!parts_.tower) return cpu_->encode_images(imgs, cancel);
        std::vector<TowerImage> in;
        in.reserve(imgs.size());
        for (const PreparedImage* p : imgs) in.push_back(tower_image(*p));
        const std::vector<float> rows = parts_.tower->encode(in, cancel);
        std::vector<std::vector<float>> out(imgs.size());
        if (rows.empty()) return out;
        size_t at = 0;
        for (size_t i = 0; i < imgs.size(); ++i) {
            const size_t n = static_cast<size_t>(imgs[i]->n_tokens(vision_.merge)) * vision_.proj_dim;
            out[i].assign(rows.begin() + static_cast<std::ptrdiff_t>(at),
                          rows.begin() + static_cast<std::ptrdiff_t>(at + n));
            at += n;
        }
        return out;
    }
    void reset() override { parts_.text ? (*parts_.text).reset(1) : (*cpu_).reset(); }
    void embed(int32_t token, float* out) const override { cpu_->embed(token, out); }
    const std::vector<float>& forward(const float* emb, int n, const Pos3* pos) override {
        if (!parts_.text) return cpu_->forward(emb, n, pos);
        const SeqChunk c{0, n, emb, pos};
        const float* logits = parts_.text->forward({c})[0];
        single_.assign(logits, logits + parts_.text->n_vocab());
        return single_;
    }
    int context_length() const override { return cpu_->context_length(); }
    size_t n_vocab() const override { return parts_.text ? parts_.text->n_vocab() : cpu_->n_vocab(); }
    int max_seqs() const override { return parts_.text ? parts_.text->max_seqs() : 1; }
    void reset_seqs(int n) override { parts_.text ? (*parts_.text).reset(n) : (*cpu_).reset(); }
    std::vector<const float*> forward_seqs(const std::vector<SeqChunk>& chunks) override {
        if (parts_.text) return parts_.text->forward(chunks);
        return cpu_->forward_seqs(chunks);
    }
    void drop_gpu() override { parts_ = {}; }

private:
    TowerImage tower_image(const PreparedImage& img) const {
        return {img.grid_h, img.grid_w, first_frame_patches(img, vision_)};
    }

    std::unique_ptr<Engine> cpu_;
    GpuParts parts_;
    VisionHparams vision_;
    std::vector<float> single_;
};

}  // namespace

std::unique_ptr<Engine> make_gpu_engine(std::unique_ptr<Engine> cpu, GpuParts parts, const VisionHparams& vision) {
    return std::make_unique<GpuEngine>(std::move(cpu), std::move(parts), vision);
}

}  // namespace tona::mineru
