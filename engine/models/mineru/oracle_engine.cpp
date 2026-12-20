// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/mineru/oracle_engine.h"

#include <utility>

#include "models/mineru/oracle_lm.h"
#include "models/mineru/oracle_vision.h"

namespace tona::mineru {

namespace {

class OracleEngine final : public Engine {
public:
    OracleEngine(const TextHparams& t, const TextWeights& tw, const VisionHparams& v, VisionWeights vw, int threads,
                 const ref::Kernels& kn)
        : lm_(t, tw, threads, kn), vision_(v), vw_(std::move(vw)), threads_(threads), kern_(kn), n_ctx_(t.n_ctx) {}

    std::vector<float> encode_image(const PreparedImage& img, const std::atomic<bool>* cancel) override {
        return ref::encode_image(img, vision_, vw_, threads_, cancel, kern_);
    }
    void reset() override { lm_.reset(); }
    void embed(int32_t token, float* out) const override { lm_.embed(token, out); }
    const std::vector<float>& forward(const float* emb, int n, const Pos3* pos) override {
        return lm_.forward(emb, n, pos);
    }
    int context_length() const override { return n_ctx_; }

private:
    ref::LmOracle lm_;
    VisionHparams vision_;
    VisionWeights vw_;
    int threads_;
    ref::Kernels kern_;
    int n_ctx_;
};

}  // namespace

std::unique_ptr<Engine> make_oracle_engine(const TextHparams& t, const TextWeights& tw, const VisionHparams& v,
                                           const VisionWeights& vw, int threads, const ref::Kernels& kn) {
    return std::make_unique<OracleEngine>(t, tw, v, vw, threads, kn);
}

}  // namespace tona::mineru
