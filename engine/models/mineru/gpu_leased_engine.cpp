// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <chrono>
#include <cstdio>
#include <utility>

#include "models/mineru/gpu_host.h"

namespace tona::mineru {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

template <class Fn>
auto timed(double* slot, Fn&& fn) {
    const auto t0 = Clock::now();
    auto r = fn();
    *slot = ms_since(t0);
    return r;
}

// Runs on the card while the host lends it, on the CPU otherwise. The card is asked for at the start of an image
// encode and of a batch; the answer holds for the rest of the page: once the page reads on the CPU, it stays there.
class LeasedEngine final : public Engine {
public:
    LeasedEngine(std::unique_ptr<Engine> cpu, std::shared_ptr<GpuHost> host, PartsMaker make, BytesFor bytes,
                 const VisionHparams& vision, int max_seqs)
        : cpu_(std::move(cpu)),
          host_(std::move(host)),
          make_(std::move(make)),
          bytes_(std::move(bytes)),
          vision_(vision),
          max_seqs_(max_seqs) {
        host_->on_take_back([this] { parts_ = {}; });
    }
    ~LeasedEngine() override { host_->on_take_back({}); }

    void begin_page() override { on_cpu_ = false, batch_on_card_ = false; }

    std::vector<float> encode_image(const PreparedImage& img, const std::atomic<bool>* cancel) override {
        auto rows = encode_images({&img}, cancel);
        return std::move(rows[0]);
    }
    std::vector<std::vector<float>> encode_images(const std::vector<const PreparedImage*>& imgs,
                                                  const std::atomic<bool>* cancel) override {
        std::vector<TowerImage> in;
        for (const PreparedImage* p : imgs) in.push_back({p->grid_h, p->grid_w, first_frame_patches(*p, vision_)});
        std::vector<float> rows;
        const bool ran = on_card(&encode_ms_, [&](GpuParts& p) {
            if (p.tower) rows = p.tower->encode(in, cancel);
            return p.tower != nullptr;
        });
        if (!ran) return timed(&encode_ms_, [&] { return cpu_->encode_images(imgs, cancel); });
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
    void reset() override { reset_seqs(1); }
    void reset_seqs(int n) override {
        batch_on_card_ = on_card(nullptr, [&](GpuParts& p) {
            if (p.text) p.text->reset(n);
            return p.text != nullptr;
        });
        if (!batch_on_card_) cpu_->reset_seqs(n);
    }
    void embed(int32_t token, float* out) const override { cpu_->embed(token, out); }
    const std::vector<float>& forward(const float* emb, int n, const Pos3* pos) override {
        if (!batch_on_card_) return cpu_->forward(emb, n, pos);
        const std::vector<const float*> r = forward_seqs({{0, n, emb, pos}});
        single_.assign(r[0], r[0] + n_vocab());
        return single_;
    }
    std::vector<const float*> forward_seqs(const std::vector<SeqChunk>& chunks) override {
        if (!batch_on_card_) return cpu_->forward_seqs(chunks);
        std::vector<const float*> out;
        const bool ran = host_->run([&](CardCtx&) {
            if (parts_.text) out = parts_.text->forward(chunks);
        });
        // The batch lost the card between two steps (a chat came): its rows are gone with the parts, so the caller
        // reads it again from the start, on the CPU path
        if (!ran || out.empty()) {
            on_cpu_ = true, batch_on_card_ = false;  // the parts go with the loan
            throw GpuYielded();
        }
        return out;
    }
    int context_length() const override { return cpu_->context_length(); }
    size_t n_vocab() const override { return cpu_->n_vocab(); }
    int max_seqs() const override { return on_cpu_ ? 1 : max_seqs_; }
    void drop_gpu() override {
        on_cpu_ = true, batch_on_card_ = false;
        host_->run([&](CardCtx&) { parts_ = {}; });
    }

private:
    // fn on the card; false: it did not run and this page continues on the CPU
    template <class Fn>
    bool on_card(const double* cpu_ms, Fn&& fn) {
        if (on_cpu_) return false;
        if (try_run(fn)) return true;
        // A chat has the card. Waiting pays when it ends sooner than the CPU would take for this call (measured on
        // the CPU path before; unknown: no wait)
        const auto wait = std::chrono::milliseconds(cpu_ms ? static_cast<int64_t>(*cpu_ms) : 0);
        if (wait.count() > 0 && host_->wait_free(wait) && try_run(fn)) return true;
        on_cpu_ = true;
        std::fprintf(stderr, "MinerU: a chat has the card, the rest of this page reads on the CPU\n");
        return false;
    }
    template <class Fn>
    bool try_run(Fn& fn) {
        bool ok = false;
        const bool ran = host_->run([&](CardCtx& card) {
            if (!parts_.tower && !parts_.text && !build(card)) return;
            ok = fn(parts_);
        });
        return ran && ok;
    }
    bool build(CardCtx& card) {
        for (const GpuPlacement placement : {GpuPlacement::Resident, GpuPlacement::Streamed}) {
            const GpuArena arena = card.lend(bytes_(placement));
            if (arena.bytes == 0) continue;
            try {
                parts_ = make_(arena, placement);
                return true;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "MinerU: no GPU path (%s)\n", e.what());
                parts_ = {};
            }
        }
        return false;
    }

    std::unique_ptr<Engine> cpu_;
    std::shared_ptr<GpuHost> host_;
    PartsMaker make_;
    BytesFor bytes_;
    VisionHparams vision_;
    int max_seqs_;
    GpuParts parts_;  // built in the lent range; dropped on the card's thread when the host takes it back
    bool on_cpu_ = false, batch_on_card_ = false;
    double encode_ms_ = 0;  // the CPU's time of the last image encode, the bound of the wait for the card
    std::vector<float> single_;
};

}  // namespace

std::unique_ptr<Engine> make_leased_engine(std::unique_ptr<Engine> cpu, std::shared_ptr<GpuHost> host,
                                           PartsMaker make_parts, BytesFor bytes, const VisionHparams& vision,
                                           int max_seqs) {
    return std::make_unique<LeasedEngine>(std::move(cpu), std::move(host), std::move(make_parts), std::move(bytes),
                                          vision, max_seqs);
}

}  // namespace tona::mineru
