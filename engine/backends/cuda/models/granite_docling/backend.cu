// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/cuda.h"
#include "backends/cuda/device.h"
#include "backends/cuda/models/granite_docling/forward.h"
#include "backends/cuda/models/granite_docling/plan.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/vram_tick.h"
#include "base/env.h"
#include "core/host_logits.h"
#include "core/memory/budget.h"
#include "core/memory/memory_refusal.h"
#include "core/memory/priority.h"

namespace tona::cuda {

namespace {

namespace gd = granite_docling;

struct GdVram {
    size_t free_bytes = 0;
    size_t reserve = 0;
    size_t usable() const { return free_bytes > reserve ? free_bytes - reserve : 0; }
};

GdVram gd_vram(const DeviceInfo& dev) {
    const size_t free_ram = static_cast<size_t>(std::max(0.0, backend::free_ram_bytes()));
    size_t free_v = effective_free_vram(dev.free_vram, dev.total_vram, free_ram, dev.integrated);
    const auto rcfg =
        backend::VramReserveConfig::from_env(backend::priority(), static_cast<int64_t>(dev.total_vram), dev.integrated);
    const size_t reserve =
        static_cast<size_t>(backend::startup_vram_reserve_bytes(rcfg, static_cast<int64_t>(free_v), 0));
    const double cap_gb = backend::vram_limit_gb();
    if (cap_gb > 0.0) free_v = std::min(free_v, static_cast<size_t>(cap_gb * 1e9));
    return {free_v, reserve};
}

size_t gd_usable_vram(const DeviceInfo& dev) { return gd_vram(dev).usable(); }

bool choose_gd_fp8(const DeviceInfo& dev) {
    return gd::gd_supports_fp8(dev.major, dev.minor) && (env::integer("TONA_CUDA_FP8", 1) != 0);
}

int choose_gd_chunk(size_t usable_vram, const GraniteDoclingModel& m, bool use_fp8, bool has_watchdog) {
    const int64_t ov = env::integer("TONA_CUDA_PREFILL_CHUNK", 0);
    if (ov >= 64) return static_cast<int>(std::min<int64_t>(ov, 4096));
    const size_t fixed =
        gd::gd_decoder_weight_bytes(m) +
        (m.has_vision_weights() ? gd::gd_vision_weight_bytes(m) + gd::gd_vision_scratch_bytes(m.hp().vision) : 0);
    return gd::gd_prefill_chunk(usable_vram, fixed, m.hp(), use_fp8, has_watchdog);
}

int choose_gd_splits(const DeviceInfo& dev, const GraniteDoclingHparams& h) {
    const int64_t ov = env::integer("TONA_CUDA_GD_SPLITS", 0);
    if (ov > 0) return static_cast<int>(std::clamp<int64_t>(ov, 1, gd::kAttnSplitsMax));
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev.device) != cudaSuccess) sms = 0;
    return gd::gd_attn_splits(sms, dev.bw_gbps, h);
}

int64_t fit_context(const DeviceInfo& dev, size_t usable_vram, const GraniteDoclingModel& m, int64_t wanted, int chunk,
                    bool use_fp8) {
    const size_t wb = gd::gd_decoder_weight_bytes(m);
    const size_t vis =
        m.has_vision_weights() ? gd::gd_vision_weight_bytes(m) + gd::gd_vision_scratch_bytes(m.hp().vision) : 0;
    const int64_t ctx = gd::gd_fit_context(m.hp(), {usable_vram, wb, vis, chunk, use_fp8, wanted});
    if (ctx < gd::kMinContext) {
        const GdVram v = gd_vram(dev);
        backend::MemoryRefusal r;
        r.model = "Granite Docling";
        r.needed_bytes = static_cast<int64_t>(wb + vis + gd::gd_scratch_bytes(m.hp(), chunk, use_fp8) +
                                              static_cast<size_t>(gd::kMinContext) * gd::gd_kv_row_bytes(m.hp()));
        r.reserve_bytes = static_cast<int64_t>(v.reserve);
        r.free_bytes = static_cast<int64_t>(v.free_bytes);
        r.total_bytes = static_cast<int64_t>(dev.total_vram);
        r.held_by_others = dev.integrated ? -1 : r.total_bytes - r.free_bytes;
        throw std::runtime_error(backend::memory_refusal_text(r));
    }
    return ctx;
}

class GraniteDoclingCudaBackend final : public backend::Backend {
public:
    GraniteDoclingCudaBackend(const GraniteDoclingModel& m, int64_t max_ctx)
        : dev_(init_device()),
          h_(m.hp()),
          usable_vram_(gd_usable_vram(dev_)),
          use_fp8_(choose_gd_fp8(dev_)),
          chunk_(choose_gd_chunk(usable_vram_, m, use_fp8_, dev_.has_watchdog)),
          max_ctx_(fit_context(dev_, usable_vram_, m, max_ctx, chunk_, use_fp8_)),
          fw_(std::make_unique<gd::Forward>(m, max_ctx_, chunk_, use_fp8_, choose_gd_splits(dev_, h_),
                                            dev_.has_watchdog ? wddm_flush_layers(dev_.wait_ms) : 0)) {
        vram_tick_.init(dev_);
        logits_.resize(static_cast<size_t>(backend::BMAX) * h_.vocab);
        info_.name = dev_.arch_name;
        info_.vram_bytes = fw_->vram_bytes();
        info_.kv_bytes = static_cast<size_t>(max_ctx_) * fw_->kv_row_bytes();
        info_.kv_format = "F16";  // the cache is __half/_Float16 (forward alloc, sizeof in export_kv)
    }

    backend::Info info() const override { return info_; }
    const backend::Stats& stats() const override { return stats_; }

    const float* forward(const int32_t* tokens, int nb) override {
        if (nb < 1 || nb > backend::BMAX) throw std::logic_error("CUDA granite_docling: pass width out of range");
        if (pos() + nb > max_ctx_) throw std::runtime_error("CUDA granite_docling: context length exceeded");
        if (!pending_.empty()) {
            fw_->set_pos(static_cast<int64_t>(tokens_.size()));
            pending_.clear();
        }
        fw_->run(tokens, nb, nb, logits_.data());
        pending_.assign(tokens, tokens + nb);
        stats_.launches += 1;
        return logits_.data();
    }

    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        if (k != 1 || slots[0] != 0) throw std::logic_error("CUDA granite_docling: one sequence only");
        return forward(tok, n[0]);
    }

    const std::vector<int32_t>& tokens() const override { return tokens_; }

    void commit(int m) override {
        if (m < 0 || m > static_cast<int>(pending_.size()))
            throw std::logic_error("CUDA granite_docling: commit out of range");
        tokens_.insert(tokens_.end(), pending_.begin(), pending_.begin() + m);
        fw_->set_pos(static_cast<int64_t>(tokens_.size()));
        pending_.clear();
    }

    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        if (n <= 0) return;
        if (pos() + n > max_ctx_) throw std::runtime_error("CUDA granite_docling: context length exceeded");
        if (nll) backend::check_prompt_ids(tokens, n, h_.vocab, true, "CUDA granite_docling prefill");
        if (!pending_.empty()) {
            fw_->set_pos(static_cast<int64_t>(tokens_.size()));
            pending_.clear();
        }
        if (nll) nll->assign(static_cast<size_t>(std::max(0, n - 1)), 0.0f);
        const int chunk = nll ? 64 : chunk_;
        std::vector<float> buf;
        if (nll) buf.resize(static_cast<size_t>(chunk) * h_.vocab);
        for (int i = 0; i < n; i += chunk) {
            throw_if_prefill_aborted();
            const int c = std::min(chunk, n - i);
            fw_->run(tokens + i, c, nll ? c : 0, nll ? buf.data() : nullptr);
            for (int t = 0; nll && t < c && i + t + 1 < n; ++t) {
                if (backend::is_virtual_token(tokens[i + t + 1])) continue;  // image row: no logit target
                (*nll)[static_cast<size_t>(i) + static_cast<size_t>(t)] = static_cast<float>(
                    backend::neg_log_p(buf.data() + static_cast<size_t>(t) * h_.vocab, h_.vocab, tokens[i + t + 1]));
            }
            tokens_.insert(tokens_.end(), tokens + i, tokens + i + c);
        }
    }

    int prefill_chunk() const override { return chunk_; }
    bool set_image_rows(const backend::ImageRows* rows) override { return fw_->set_image_rows(rows); }

    void reset() override {
        (*fw_).reset();
        tokens_.clear();
        pending_.clear();
        has_saved_ = false;
        snap_tokens_.clear();
    }
    void recover() override { reset(); }
    int64_t pos() const override { return static_cast<int64_t>(tokens_.size()); }
    int64_t max_ctx() const override { return max_ctx_; }

    void save_state() override {
        if (!pending_.empty()) throw std::logic_error("CUDA granite_docling: save_state with uncommitted pass");
        has_saved_ = true;
        snap_tokens_ = tokens_;
    }
    void load_state() override {
        if (!has_saved_) throw std::logic_error("CUDA granite_docling: load_state without save_state");
        tokens_ = snap_tokens_;
        fw_->set_pos(static_cast<int64_t>(tokens_.size()));
        pending_.clear();
    }
    bool has_state() const override { return has_saved_; }
    const std::vector<int32_t>& snap_tokens() const override { return snap_tokens_; }
    const std::vector<int32_t>& snap_tokens_of(int) const override { return snap_tokens_; }

    void stash(backend::HostSnap& s) const override {
        if (!has_saved_) throw std::logic_error("CUDA granite_docling: stash without save_state");
        s.pos = static_cast<int64_t>(snap_tokens_.size());
        s.tokens = snap_tokens_;
        s.state.clear();
        s.kv.resize(static_cast<size_t>(s.pos) * fw_->kv_row_bytes());
        fw_->export_kv(s.kv.data(), s.pos);
        s.dring.clear();
        s.pool.clear();
    }
    size_t stash_bytes() const override { return has_saved_ ? snap_tokens_.size() * fw_->kv_row_bytes() : 0; }
    void unstash(const backend::HostSnap& s) override {
        if (!snap_fits(s)) throw std::runtime_error("CUDA granite_docling: incompatible snapshot");
        fw_->import_kv(s.kv.data(), s.pos);
        tokens_ = snap_tokens_ = s.tokens;
        fw_->set_pos(s.pos);
        has_saved_ = true;
        pending_.clear();
    }
    bool snap_fits(const backend::HostSnap& s) const override {
        return s.pos >= 0 && s.pos <= max_ctx_ && s.tokens.size() == static_cast<size_t>(s.pos) && s.state.empty() &&
               s.kv.size() == static_cast<size_t>(s.pos) * fw_->kv_row_bytes();
    }
    size_t kv_row_bytes() const override { return fw_->kv_row_bytes(); }
    bool vram_tick() override { return vram_tick_.tick(info_.vram_bytes); }
    bool take_park_request() override { return vram_tick_.take_park_request(); }

private:
    DeviceInfo dev_;
    const GraniteDoclingHparams& h_;
    size_t usable_vram_ = 0;
    bool use_fp8_ = false;
    int chunk_ = 1024;
    int64_t max_ctx_ = 0;
    std::unique_ptr<gd::Forward> fw_;
    std::vector<float> logits_;
    std::vector<int32_t> tokens_, pending_, snap_tokens_;
    bool has_saved_ = false;
    CudaVramTicker vram_tick_;
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const GraniteDoclingModel& m, const backend::CreateOptions& o) {
    if (o.drafter || !o.feat_layers.empty()) throw std::runtime_error("CUDA granite_docling: drafter is not supported");
    if (o.mtp) throw std::runtime_error("CUDA granite_docling: MTP is not supported");
    return std::make_unique<GraniteDoclingCudaBackend>(m, o.max_ctx);
}

}  // namespace tona::cuda
