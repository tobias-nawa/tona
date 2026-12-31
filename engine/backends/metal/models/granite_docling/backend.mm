// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Backend of Granite Docling V2 (500M and 2B) on Metal: passes of up to BMAX tokens, TONA_SEQS slots, save points
// and stashes, chunked prefill, image-row injection, and unified-memory budget planning via plan.h.
#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>

#include "backends/metal/metal.h"
#include "backends/metal/models/granite_docling/plan.h"
#include "backends/metal/models/granite_docling/runner.h"
#include "base/env.h"
#include "core/host_logits.h"
#include "core/memory/memory_refusal.h"

namespace tona::metal {

namespace {

[[noreturn]] void unsupported(const char* what) {
    throw std::runtime_error(std::string("Metal backend (granite_docling): ") + what + " is not supported");
}

std::string device_name(id<MTLDevice> dev) {
    std::string n = "metal-";
    const char* name = dev.name.UTF8String;
    for (const char* p = name ? name : ""; *p; ++p)
        n += *p == ' ' ? '-' : static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
    return n;
}

int seqs_from_env() { return static_cast<int>(std::clamp<int64_t>(env::integer("TONA_SEQS", 1), 1, backend::SMAX)); }

int chunk_from_env(uint64_t working_set, uint64_t fixed_weights, const GraniteDoclingHparams& h, bool kv_fp16) {
    const int def = gd::gd_prefill_chunk(working_set, fixed_weights, h, kv_fp16);
    return static_cast<int>(std::clamp<int64_t>(env::integer("TONA_PREFILL_CHUNK", def) / 32 * 32, 0, 4096));
}

int64_t fitted_ctx(const Device& dev, const Weights& w, const GraniteDoclingModel& m, int64_t wanted, int seqs,
                   int chunk) {
    const bool kv_fp16 = env::integer("TONA_METAL_KV_FP16", 1) != 0;
    const uint64_t vis_b =
        m.has_vision_weights() ? gd::gd_vision_weight_bytes(m) + gd::gd_vision_scratch_bytes(m.hp().vision) : 0;
    const gd::ContextFitRequest req{dev.dev().recommendedMaxWorkingSetSize,
                                    w.mapped_bytes(),
                                    vis_b,
                                    std::max(chunk, gd::BMAX),
                                    seqs,
                                    kv_fp16,
                                    wanted};
    const int64_t ctx = gd::gd_fit_context(m.hp(), req);
    if (ctx <= 0) {
        backend::MemoryRefusal r;
        r.model = "Granite Docling";
        r.what = "memory";
        r.machine = "Mac";
        r.limit = backend::MemoryLimit::SystemGrant;
        r.needed_bytes = (int64_t)(w.mapped_bytes() + vis_b);
        r.free_bytes = r.total_bytes = (int64_t)dev.dev().recommendedMaxWorkingSetSize;
        throw std::runtime_error(backend::memory_refusal_text(r));
    }
    return ctx;
}

class GraniteDoclingBackend final : public backend::Backend {
public:
    GraniteDoclingBackend(const GraniteDoclingModel& m, const backend::CreateOptions& o)
        : w_(dev_, m.gguf()),
          seqs_(seqs_from_env()),
          chunk_(chunk_from_env(dev_.dev().recommendedMaxWorkingSetSize, w_.mapped_bytes(), m.hp(),
                                env::integer("TONA_METAL_KV_FP16", 1) != 0)),
          max_ctx_(fitted_ctx(dev_, w_, m, o.max_ctx, seqs_, chunk_)),
          run_(dev_, w_, m, max_ctx_, seqs_, chunk_),
          vocab_(m.hp().vocab) {
        if (o.drafter || !o.feat_layers.empty()) unsupported("the DFlash drafter");
        if (o.mtp) unsupported("an MTP head file");
        dev_.keepalive_reads(w_.buffers());
        info_.name = device_name(dev_.dev());
        info_.vram_bytes = w_.mapped_bytes() + dev_.allocated();
        info_.unified_heap_bytes = dev_.allocated();
        info_.kv_bytes = static_cast<uint64_t>(run_.seqs()) * static_cast<uint64_t>(max_ctx_) * run_.layout().kv_row();
        info_.kv_format = run_.layout().kv_format;
    }

    backend::Info info() const override { return info_; }
    const backend::Stats& stats() const override { return stats_; }

    const float* forward(const int32_t* tokens, int nb) override {
        const int slot = run_.slot();
        return forward_multi(&slot, &nb, 1, tokens);
    }
    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        const float* lg = run_.forward(slots, n, k, tok);
        stats_.launches += k;
        return lg;
    }
    void commit(int m) override { run_.commit(m); }

    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        if (nll) backend::check_prompt_ids(tokens, n, vocab_, true, "Metal granite_docling prefill");
        run_.set_stop(&prefill_abort());
        if (run_.chunk() > 0) return run_.prefill(tokens, n, nll);
        if (nll) nll->assign(n > 1 ? n - 1 : 0, 0.0f);
        const int slot = run_.slot();
        for (int i = 0; i < n; i += gd::BMAX) {
            throw_if_prefill_aborted();
            const int nb = std::min(gd::BMAX, n - i);
            const float* lg = run_.forward(&slot, &nb, 1, tokens + i);
            for (int t = 0; nll && t < nb && i + t + 1 < n; ++t) {
                if (backend::is_virtual_token(tokens[i + t + 1])) continue;  // image row: no logit target
                (*nll)[i + t] = static_cast<float>(
                    backend::neg_log_p(lg + static_cast<size_t>(t) * vocab_, vocab_, tokens[i + t + 1]));
            }
            run_.commit(nb);
        }
    }
    int prefill_chunk() const override { return run_.chunk(); }
    bool set_image_rows(const backend::ImageRows* rows) override { return run_.set_image_rows(rows); }
    void reset() override { run_.reset(); }
    void recover() override { run_.reset(); }
    int64_t pos() const override { return run_.cur().pos; }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return run_.cur().tokens; }

    void save_state() override { run_.save_state(); }
    void load_state() override { run_.load_state(); }
    bool has_state() const override { return run_.cur().snap; }
    const std::vector<int32_t>& snap_tokens() const override { return run_.cur().snap_tokens; }
    const std::vector<int32_t>& snap_tokens_of(int s) const override { return run_.at(s).snap_tokens; }
    void stash(backend::HostSnap& s) const override { run_.stash(s); }
    size_t stash_bytes() const override { return run_.stash_bytes(); }
    void unstash(const backend::HostSnap& s) override { run_.unstash(s); }
    bool snap_fits(const backend::HostSnap& s) const override { return run_.snap_fits(s); }
    size_t kv_row_bytes() const override { return run_.layout().kv_row(); }

    int seqs() const override { return run_.seqs(); }
    int slot() const override { return run_.slot(); }
    void use_slot(int s) override { run_.use(s); }

private:
    Device dev_;
    Weights w_;
    int seqs_;
    int chunk_;
    int64_t max_ctx_;
    gd::Runner run_;
    uint32_t vocab_;
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const GraniteDoclingModel& m, const backend::CreateOptions& o) {
    return std::make_unique<GraniteDoclingBackend>(m, o);
}

}  // namespace tona::metal
