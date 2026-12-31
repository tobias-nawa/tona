// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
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
    LeasedEngine(std::unique_ptr<Engine> cpu, std::shared_ptr<GpuHost> host, LeasedPlan plan,
                 const VisionHparams& vision)
        : cpu_(std::move(cpu)),
          host_(std::move(host)),
          make_(std::move(plan.make)),
          bytes_(std::move(plan.bytes)),
          vision_(vision),
          max_seqs_(plan.max_seqs),
          n_vocab_(plan.n_vocab) {
        host_->on_take_back([this] { drop_parts(); });
    }
    ~LeasedEngine() override { host_->on_take_back({}); }

    // The page starts on the card when it is free: the parts are built here, so the group size is known before the
    // first read (max_seqs() only reports it)
    void begin_page() override { begin_page(nullptr); }
    void begin_page(const std::atomic<bool>* cancel) override {
        on_cpu_ = false, batch_on_card_ = false, gpu_failed_ = false;
        if (page_cpu_ms_ > 0 && page_card_ms_ == 0) last_cpu_page_ms_ = page_cpu_ms_;  // a page read wholly on the CPU
        page_cpu_ms_ = page_card_ms_ = 0;
        region_card_ms_ = region_cpu_ms_ = card_ms_ = cpu_ms_ = 0;
        first_region_ = first_encode_ = true;
        wait_for_load(cancel);
        if (on_cpu_) return;
        on_card(nullptr, [](GpuParts&, CardCtx&) { return true; });
    }

    // Between two groups of regions, never inside one: a page that went to the CPU because a chat came asks for the
    // card again when no chat runs or waits and the groups left are worth it. Worth it: the card time of the rest plus
    // the last lend and return is below the CPU time of the rest, both from this page's own groups. The CPU time is
    // measured first (a group that ran on the CPU), the card time is not needed (a page that never was on the card).
    void begin_region(int calls_left) override {
        close_region();
        if (!on_cpu_ || gpu_failed_ || calls_left < 1) return;
        if (!host_->wait_free(std::chrono::milliseconds(0))) return;
        // The CPU time of a group is known once one ran on the CPU; before that the card is simply asked (a refusal
        // costs nothing). Each group is read wholly on one side: the card and the CPU give the same text per block
        // (record 2026-12-24-cuda-page-reader.md: the page text equals the CPU
        // reader's), so the side may change between two blocks
        if (cpu_ms_ > 0) {
            const double lend = lend_ms_ + host_->return_ms();
            if (card_ms_ * calls_left + lend >= cpu_ms_ * calls_left) return;
        }
        on_cpu_ = false;
        on_card(nullptr, [](GpuParts&, CardCtx&) { return true; });
    }

    std::vector<float> encode_image(const PreparedImage& img, const std::atomic<bool>* cancel) override {
        auto rows = encode_images({&img}, cancel);
        return std::move(rows[0]);
    }
    std::vector<std::vector<float>> encode_images(const std::vector<const PreparedImage*>& imgs,
                                                  const std::atomic<bool>* cancel) override {
        const Spent spent(*this);
        std::vector<TowerImage> in;
        in.reserve(imgs.size());
        for (const PreparedImage* p : imgs) in.push_back({p->grid_h, p->grid_w, first_frame_patches(*p, vision_)});
        // Only the first call of a page is watched: the layout call is by far the longest read, and a group of calls
        // is never split between the engines
        const bool watch = first_encode_;
        first_encode_ = false;
        // Two rounds: a CPU read that the card's coming free stops (a chat that ended while the call ran) starts over
        // on the card; the second CPU read is not watched, so a call is read twice at most
        for (int round = 0; round < 2; ++round) {
            std::vector<float> rows;
            bool yielded = false;
            const bool ran = tower_on_card(in, cancel, rows, yielded);
            if (!yielded && ran) return split_rows(rows, imgs);
            if (yielded) on_cpu_ = true;
            bool freed = false;
            auto out = round == 0 && watch ? read_watched(imgs, cancel, freed)
                                           : timed(&encode_ms_, [&] { return cpu_->encode_images(imgs, cancel); });
            if (!freed) return out;
            on_cpu_ = false;
        }
        return {};
    }
    void reset() override { reset_seqs(1); }
    void reset_seqs(int n) override {
        const Spent spent(*this);
        batch_on_card_ = on_card(nullptr, [&](GpuParts& p, CardCtx&) {
            if (p.text) p.text->reset(n);
            return p.text != nullptr;
        });
        if (!batch_on_card_) cpu_->reset_seqs(n);
    }
    void embed(int32_t token, float* out) const override { cpu_->embed(token, out); }
    const std::vector<float>& forward(const float* emb, int n, const Pos3* pos) override {
        const Spent spent(*this);
        if (!batch_on_card_) return cpu_->forward(emb, n, pos);
        const std::vector<const float*> r = forward_seqs({{0, n, emb, pos}});
        single_.assign(r[0], r[0] + n_vocab());
        return single_;
    }
    std::vector<const float*> forward_seqs(const std::vector<SeqChunk>& chunks) override {
        const Spent spent(*this);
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
    size_t n_vocab() const override { return n_vocab_; }  // the CPU engine does not report one
    // The page asks before its first call how many sequences it may run at once: the parts are built for that answer
    // (the lent range may only hold fewer than planned), so this builds them
    int max_seqs() const override { return on_cpu_ || built_seqs_ < 1 ? 1 : built_seqs_; }
    void drop_gpu() override {
        on_cpu_ = true, batch_on_card_ = false, gpu_failed_ = true;
        host_->run([&](CardCtx&) { drop_parts(); });
    }

private:
    // The time of the calls of one group, on the side that ran them
    struct Spent {
        explicit Spent(LeasedEngine& e) : e_(e), t0_(Clock::now()), card_(!e.on_cpu_) {}
        ~Spent() {
            const double ms = ms_since(t0_);
            const bool on_card = card_ && !e_.on_cpu_;
            (on_card ? e_.region_card_ms_ : e_.region_cpu_ms_) += ms;
            (on_card ? e_.page_card_ms_ : e_.page_cpu_ms_) += ms;
        }
        LeasedEngine& e_;
        Clock::time_point t0_;
        bool card_;
    };
    // A group that ran wholly on one side gives its time to that side (the first group of a page, the layout call,
    // is of another size and counts for neither)
    void close_region() {
        const bool card_only = region_card_ms_ > 0 && region_cpu_ms_ == 0,
                   cpu_only = region_cpu_ms_ > 0 && region_card_ms_ == 0;
        if (!first_region_ && card_only) card_ms_ = region_card_ms_;
        if (!first_region_ && cpu_only) cpu_ms_ = region_cpu_ms_;
        first_region_ = false, region_card_ms_ = region_cpu_ms_ = 0;
    }
    // A chat that arrives stops the tower between two layers. The page then waits for the card as long as the CPU would
    // need for this call (measured before), once; else the call is read again on the CPU
    bool tower_on_card(const std::vector<TowerImage>& in, const std::atomic<bool>* cancel, std::vector<float>& rows,
                       bool& yielded) {
        bool ran = false;
        yielded = true;
        for (int attempt = 0; attempt < 2 && yielded; ++attempt) {
            yielded = false;
            ran = on_card(&encode_ms_, [&](GpuParts& p, CardCtx& card) {
                if (!p.tower) return false;
                const std::atomic<bool>* chat = card.yield_flag();
                p.tower->set_yield(chat);
                rows = p.tower->encode(in, cancel);
                // Stopped by a chat and not by the user: the call is not lost to a cancel
                yielded = rows.empty() && chat && chat->load() && !(cancel && cancel->load());
                return true;
            });
            if (yielded && !host_->wait_free(std::chrono::milliseconds(static_cast<int64_t>(encode_ms_)))) break;
        }
        return ran;
    }
    // The CPU read of one call, stopped when the card comes free: the card reads the whole call in a fraction of the
    // CPU time (the rest of the call is lost, at most the layer in progress is finished first)
    std::vector<std::vector<float>> read_watched(const std::vector<const PreparedImage*>& imgs,
                                                 const std::atomic<bool>* cancel, bool& freed) {
        std::atomic<bool> stop{false}, done{false};
        std::thread watcher([&] {
            while (!done.load()) {
                if (cancel && cancel->load()) {
                    stop = true;
                    return;
                }
                if (host_->wait_free(std::chrono::milliseconds(0))) {
                    freed = true, stop = true;
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        });
        // Joined on every way out: the CPU read may throw, and `freed` is read only after the join
        const auto finish = [&] {
            done = true;
            if (watcher.joinable()) watcher.join();
        };
        struct Guard {
            const decltype(finish)& run;
            ~Guard() { run(); }
        } const guard{finish};
        double ms = 0;
        auto out = timed(&ms, [&] { return cpu_->encode_images(imgs, &stop); });
        finish();
        if (!stop.load()) encode_ms_ = ms;  // a stopped read is no measure of the call
        return out;
    }
    // The rows of all images in order, cut per image
    std::vector<std::vector<float>> split_rows(const std::vector<float>& rows,
                                               const std::vector<const PreparedImage*>& imgs) const {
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
    void drop_parts() { parts_ = {}, built_seqs_ = 0; }
    // A chat model is loading and takes the memory: the page waits for the end of the load, as a chat request does,
    // unless the CPU is certain to be sooner (the load needs longer than the last page read wholly on the CPU took;
    // both measured). Nothing known: wait up to a bounded limit. The page then starts on the card.
    static constexpr int64_t kMaxLoadWaitMs = 30000;
    void wait_for_load(const std::atomic<bool>* cancel) {
        const HostLoad load = host_->load_state();
        if (!load.loading) return;
        if (load.remaining_ms >= 0 && last_cpu_page_ms_ > 0 && load.remaining_ms > last_cpu_page_ms_) {
            on_cpu_ = true;  // begin_region asks for the card again before each group
            return;
        }
        const auto deadline = Clock::now() + std::chrono::milliseconds(kMaxLoadWaitMs);
        while (host_->load_state().loading) {
            if ((cancel && cancel->load(std::memory_order_acquire)) || Clock::now() >= deadline) {
                on_cpu_ = true;
                return;
            }
            if (host_->wait_loaded(std::chrono::milliseconds(250))) return;
        }
    }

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
        std::fprintf(stderr, "MinerU: the card is not free, the rest of this page reads on the CPU\n");
        return false;
    }
    template <class Fn>
    bool try_run(Fn& fn) {
        bool ok = false;
        const bool ran = host_->run([&](CardCtx& card) {
            if (!parts_.tower && !parts_.text && !build(card)) return;
            ok = fn(parts_, card);
        });
        return ran && ok;
    }
    // Tried in this order: the tower resident, the tower streamed, then fewer sequences at once (half as many, down to
    // one; the text cache is the part that shrinks), then none: the CPU
    bool build(CardCtx& card) {
        std::vector<ReaderShape> shapes = {{GpuPlacement::Resident, max_seqs_}, {GpuPlacement::Streamed, max_seqs_}};
        for (int seqs = max_seqs_ / 2; seqs >= 1; seqs /= 2) shapes.push_back({GpuPlacement::Streamed, seqs});
        const auto t0 = Clock::now();
        for (const ReaderShape& shape : shapes) {
            const GpuArena arena = card.lend(bytes_(shape));
            if (arena.bytes == 0) continue;
            try {
                parts_ = make_(arena, shape);
                built_seqs_ = shape.seqs;
                lend_ms_ = ms_since(t0);
                std::fprintf(stderr, "MinerU: reader on the card: %.0f MB lent, %d sequences, tower %s\n",
                             static_cast<double>(arena.bytes) / 1e6, shape.seqs,
                             shape.placement == GpuPlacement::Resident ? "resident" : "streamed");
                return true;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "MinerU: no GPU path (%s)\n", e.what());
                drop_parts();
            }
        }
        std::fprintf(
            stderr, "MinerU: the reader needs %.0f MB on the card at least, %.0f MB can be lent: reading on the CPU\n",
            static_cast<double>(bytes_({GpuPlacement::Streamed, 1})) / 1e6, static_cast<double>(card.lendable()) / 1e6);
        return false;
    }

    std::unique_ptr<Engine> cpu_;
    std::shared_ptr<GpuHost> host_;
    PartsMaker make_;
    BytesFor bytes_;
    VisionHparams vision_;
    int max_seqs_;
    size_t n_vocab_;
    GpuParts parts_;  // built in the lent range; dropped on the card's thread when the host takes it back
    int built_seqs_ = 0;
    bool on_cpu_ = false, batch_on_card_ = false;
    // This page's own times per group (ms): the card's, the CPU's, and the one group in progress; the cost of the last
    // lend (all pages)
    double card_ms_ = 0, cpu_ms_ = 0, region_card_ms_ = 0, region_cpu_ms_ = 0, lend_ms_ = 0;
    bool first_region_ = true, first_encode_ = true, gpu_failed_ = false;
    double page_cpu_ms_ = 0, page_card_ms_ = 0, last_cpu_page_ms_ = 0;
    double encode_ms_ = 0;  // the CPU's time of the last image encode, the bound of the wait for the card
    std::vector<float> single_;
};

}  // namespace

std::unique_ptr<Engine> make_leased_engine(std::unique_ptr<Engine> cpu, std::shared_ptr<GpuHost> host, LeasedPlan plan,
                                           const VisionHparams& vision) {
    return std::make_unique<LeasedEngine>(std::move(cpu), std::move(host), std::move(plan), vision);
}

}  // namespace tona::mineru
