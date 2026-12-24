// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/cuda.h"
#include "backends/cuda/device.h"
#include "backends/cuda/fp8_limits.h"
#include "backends/cuda/kv_pieces.h"
#include "backends/cuda/models/ministral3/forward.h"
#include "backends/cuda/models/ministral3/kernels.h"
#include "backends/cuda/models/ministral3/work_shapes.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/split_pick.h"
#include "backends/cuda/vram_tick.h"
#include "base/env.h"
#include "core/host_logits.h"
#include "core/memory/budget.h"
#include "core/memory/memory_refusal.h"
#include "core/memory/priority.h"
#include "core/scratch_loan.h"

namespace tona::cuda {

namespace {

struct M3Vram {
    size_t free_bytes = 0;
    size_t reserve = 0;
    size_t usable() const { return free_bytes > reserve ? free_bytes - reserve : 0; }
};

M3Vram m3_vram(const DeviceInfo& dev) {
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

size_t m3_usable_vram(const DeviceInfo& dev) { return m3_vram(dev).usable(); }

int choose_m3_chunk(size_t usable_vram, bool has_watchdog) {
    const int64_t ov = env::integer("TONA_PREFILL_CHUNK", 0);
    if (ov >= 64) return static_cast<int>(std::min<int64_t>(ov, 4096));
    return ministral3::m3_default_chunk(usable_vram, has_watchdog);
}

int choose_m3_splits(const DeviceInfo& dev, const Mistral3Hparams& h) {
    const int64_t ov = env::integer("TONA_CUDA_M3_SPLITS", 0);
    if (ov > 0) return static_cast<int>(std::clamp<int64_t>(ov, 1, ministral3::kM3AttnSplitsMax));
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev.device) != cudaSuccess) sms = 0;
    return m3_attn_splits(sms, dev.bw_gbps, static_cast<int>(h.n_head), static_cast<int>(h.n_head_kv),
                          static_cast<int>(h.head_dim));
}

bool choose_m3_fp8(const DeviceInfo& dev, const Mistral3Hparams& h) {
    return m3_fp8_supported(dev.major, dev.minor, static_cast<int>(h.d), static_cast<int>(h.d_ff),
                            static_cast<int>(h.n_head * h.head_dim)) &&
           (env::integer("TONA_CUDA_FP8", 1) != 0);
}

ministral3::M3Pass choose_m3_pass(const DeviceInfo& dev, const Mistral3Hparams& h, int chunk) {
    return {chunk, choose_m3_fp8(dev, h), choose_m3_splits(dev, h)};
}

// The work buffers are the sum of the shapes the forward pass allocates (ministral3/work_shapes.h), for the pass the
// backend runs with
int64_t fit_context(const DeviceInfo& dev, size_t usable_vram, const Mistral3Model& m, int64_t wanted,
                    const ministral3::M3Pass& pass) {
    const int64_t scratch = static_cast<int64_t>(ministral3::m3_work(m.hp(), pass).total());
    const int64_t fixed = static_cast<int64_t>(ministral3::Forward::weight_bytes(m)) + scratch;
    const int64_t avail = static_cast<int64_t>(usable_vram) - fixed;
    const int64_t row = static_cast<int64_t>(ministral3::Forward::plan_row_bytes(m.hp()));
    const int64_t fit = avail > 0 ? avail / row : 0;
    if (fit < 256) {
        const M3Vram v = m3_vram(dev);
        backend::MemoryRefusal r;
        r.model = "Ministral 3";
        r.needed_bytes = fixed + 256 * row;
        r.reserve_bytes = static_cast<int64_t>(v.reserve);
        r.free_bytes = static_cast<int64_t>(v.free_bytes);
        r.total_bytes = static_cast<int64_t>(dev.total_vram);
        r.held_by_others = dev.integrated ? -1 : r.total_bytes - r.free_bytes;
        throw std::runtime_error(backend::memory_refusal_text(r));
    }
    const int64_t cap = std::min<int64_t>(fit, static_cast<int64_t>(m.hp().native_context));
    return wanted > 0 ? std::min(wanted, cap) : cap;
}

class Mistral3CudaBackend final : public backend::Backend {
public:
    Mistral3CudaBackend(const Mistral3Model& m, int64_t max_ctx)
        : dev_(init_device_for_kv()),
          h_(m.hp()),
          usable_vram_(m3_usable_vram(dev_)),
          chunk_(choose_m3_chunk(usable_vram_, dev_.has_watchdog)),
          pass_(choose_m3_pass(dev_, h_, chunk_)),
          reserve_(m3_vram(dev_).reserve),
          max_ctx_(fit_context(dev_, usable_vram_, m, max_ctx, pass_)),
          fw_(std::make_unique<ministral3::Forward>(m, max_ctx_, pass_.chunk, pass_.fp8, pass_.splits,
                                                    dev_.has_watchdog ? wddm_flush_layers(dev_.wait_ms) : 0)) {
        vram_tick_.init(dev_);
        loan_.allow(fw_->kv_block_bytes());
        logits_.resize(static_cast<size_t>(backend::BMAX) * h_.vocab);
        info_.name = dev_.arch_name;
        info_.vram_bytes = fw_->vram_bytes();
        info_.kv_bytes = static_cast<size_t>(max_ctx_) * fw_->kv_row_bytes();
        info_.kv_format = tona::kv8::state_name(fw_->kv_state_format());  // what Forward::alloc_buffers allocated
        log_load(m);
    }

    backend::Info info() const override { return info_; }

    // The reserve the start kept free, reported like the other backends (/status vram_reserve)
    backend::KvPoolStats kv_pool_stats() const override {
        backend::KvPoolStats st = backend::Backend::kv_pool_stats();
        st.headroom_bytes = st.vram_reserve_floor_bytes = st.vram_effective_reserve_bytes = reserve_;
        return st;
    }
    const backend::Stats& stats() const override { return stats_; }

    const float* forward(const int32_t* tokens, int nb) override {
        loan_.check_pass();
        if (nb < 1 || nb > backend::BMAX) throw std::logic_error("CUDA mistral3: pass width out of range");
        if (pos() + nb > max_ctx_) throw std::runtime_error("CUDA mistral3: context length exceeded");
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
        if (k != 1 || slots[0] != 0) throw std::logic_error("CUDA mistral3: one sequence only");
        return forward(tok, n[0]);
    }

    const std::vector<int32_t>& tokens() const override { return tokens_; }

    // The cache is lent to the page reader or the image encoder between passes. Its live rows (those below the
    // position, the rows of an uncommitted pass included) go to host RAM and come back to the same addresses, so the
    // captured decode graph stays valid. No room in host RAM: nothing is lent and the caller reads on the CPU.
    void* lend_scratch(size_t bytes) override {
        if (bytes == 0 || bytes > fw_->kv_block_bytes() || !loan_.can_lend()) return nullptr;
        lent_rows_ = live_rows();
        if (!fw_->save_kv_block(lent_rows_, lent_host_)) return nullptr;
        return loan_.lend(bytes, fw_->kv_block(), fw_->kv_block_bytes(), [] {});
    }
    size_t lend_capacity() const override { return fw_->kv_block_bytes(); }
    void return_scratch() override {
        if (!loan_.lent()) return;
        fw_->restore_kv_block(lent_rows_, lent_host_);
        loan_.give_back();
    }

    void commit(int m) override {
        if (m < 0 || m > static_cast<int>(pending_.size())) {
            throw std::logic_error("CUDA mistral3: commit out of range");
        }
        tokens_.insert(tokens_.end(), pending_.begin(), pending_.begin() + m);
        fw_->set_pos(static_cast<int64_t>(tokens_.size()));
        pending_.clear();
    }

    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override {
        if (n <= 0) return;
        loan_.check_pass();
        if (pos() + n > max_ctx_) throw std::runtime_error("CUDA mistral3: context length exceeded");
        if (nll) backend::check_prompt_ids(tokens, n, h_.vocab, false, "CUDA mistral3 prefill");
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
                (*nll)[static_cast<size_t>(i) + static_cast<size_t>(t)] = static_cast<float>(
                    backend::neg_log_p(buf.data() + static_cast<size_t>(t) * h_.vocab, h_.vocab, tokens[i + t + 1]));
            }
            tokens_.insert(tokens_.end(), tokens + i, tokens + i + c);
        }
    }

    int prefill_chunk() const override { return chunk_; }

    void reset() override {
        loan_.check_pass();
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
        if (!pending_.empty()) throw std::logic_error("CUDA mistral3: save_state with uncommitted pass");
        has_saved_ = true;
        snap_tokens_ = tokens_;
    }
    void load_state() override {
        if (!has_saved_) throw std::logic_error("CUDA mistral3: load_state without save_state");
        tokens_ = snap_tokens_;
        fw_->set_pos(static_cast<int64_t>(tokens_.size()));
        pending_.clear();
    }
    bool has_state() const override { return has_saved_; }
    const std::vector<int32_t>& snap_tokens() const override { return snap_tokens_; }
    const std::vector<int32_t>& snap_tokens_of(int) const override { return snap_tokens_; }

    void stash(backend::HostSnap& s) const override {
        if (!has_saved_) throw std::logic_error("CUDA mistral3: stash without save_state");
        s.pos = static_cast<int64_t>(snap_tokens_.size());
        s.tokens = snap_tokens_;
        s.state.clear();
        s.kv.resize(static_cast<size_t>(s.pos) * fw_->kv_row_bytes());
        fw_->export_kv(s.kv.data(), s.pos);
        s.dring.clear();
        s.pool.clear();
    }
    bool stash_in_pieces() const override { return true; }
    std::vector<size_t> stash_plane_bytes() const override { return kv_plane_widths(fw_->kv_planes()); }
    void stash_head(backend::HostSnap& s) const override {
        if (!has_saved_) throw std::logic_error("CUDA mistral3: stash without save_state");
        s.pos = static_cast<int64_t>(snap_tokens_.size());
        s.tokens = snap_tokens_;
        s.state.clear(), s.kv.clear(), s.dring.clear(), s.pool.clear();
    }
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const override {
        fw_->export_kv_rows(plane, row0, rows, scratch);
        return scratch;
    }
    size_t stash_bytes() const override { return has_saved_ ? snap_tokens_.size() * fw_->kv_row_bytes() : 0; }
    void unstash(const backend::HostSnap& s) override {
        if (!snap_fits(s)) throw std::runtime_error("CUDA mistral3: incompatible snapshot");
        fw_->import_kv(s.kv_data(), s.pos, s.kv_view != nullptr);
        tokens_ = snap_tokens_ = s.tokens;
        fw_->set_pos(s.pos);
        has_saved_ = true;
        pending_.clear();
    }
    bool snap_fits(const backend::HostSnap& s) const override {
        return s.pos >= 0 && s.pos <= max_ctx_ && s.tokens.size() == static_cast<size_t>(s.pos) && s.state.empty() &&
               s.kv_size() == static_cast<size_t>(s.pos) * fw_->kv_row_bytes();
    }
    size_t state_bytes() const override { return 0; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return fw_->kv_row_bytes(); }

    int seqs() const override { return 1; }
    int slot() const override { return 0; }
    void use_slot(int s) override {
        if (s != 0) throw std::logic_error("CUDA mistral3: one sequence only");
    }
    bool vram_tick() override { return vram_tick_.tick(info_.vram_bytes); }
    bool take_park_request() override { return vram_tick_.take_park_request(); }

    void draft(int, const float*, int) override { unsupported("DFlash"); }
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }
    bool has_mtp() const override { return false; }
    backend::MtpPick mtp_fill(int32_t) override { unsupported("MTP"); }
    backend::MtpPick mtp_step(int32_t) override { unsupported("MTP"); }
    void mtp_step_multi(const int*, const int32_t*, int, backend::MtpPick*) override { unsupported("MTP"); }
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

private:
    [[noreturn]] static void unsupported(const char* what) {
        throw std::runtime_error(std::string("CUDA mistral3: ") + what + " is not supported");
    }

    // One line at the load: what the plan counted and what the card has left; with TONA_CUDA_ALLOC_CHECK=1 also every
    // work buffer with its bytes
    void log_load(const Mistral3Model& m) const {
        size_t free_b = 0, total = 0;
        if (cudaMemGetInfo(&free_b, &total) != cudaSuccess) return;
        const ministral3::M3Work work = ministral3::m3_work(h_, pass_);
        const double mib = 1.0 / (1 << 20);
        std::fprintf(stderr,
                     "cuda mistral3: weights %.0f MiB, work buffers %.0f MiB (chunk %d, fp8 %d, splits %d), KV %lld "
                     "positions %.0f MiB; reserve %.0f MiB kept, %.0f MiB free after the load\n",
                     static_cast<double>(ministral3::Forward::weight_bytes(m)) * mib,
                     static_cast<double>(work.total()) * mib, pass_.chunk,
                     ministral3::m3_fp8_active(h_, pass_.fp8) ? 1 : 0, pass_.splits, static_cast<long long>(max_ctx_),
                     static_cast<double>(info_.kv_bytes) * mib, static_cast<double>(reserve_) * mib,
                     static_cast<double>(free_b) * mib);
        if (!env::flag("TONA_CUDA_ALLOC_CHECK")) return;
        for (size_t i = 0; i < ministral3::kBufCount; i++)
            if (work.bytes[i] > 0)
                std::fprintf(stderr, "cuda mistral3: buffer %s %zu\n", ministral3::M3Work::name(i), work.bytes[i]);
    }

    size_t live_rows() const { return std::min(static_cast<size_t>(max_ctx_), tokens_.size() + pending_.size()); }

    DeviceInfo dev_;
    const Mistral3Hparams& h_;
    size_t usable_vram_ = 0;
    int chunk_ = ministral3::kM3PrefillChunk;
    ministral3::M3Pass pass_;
    size_t reserve_ = 0;
    int64_t max_ctx_ = 0;
    std::unique_ptr<ministral3::Forward> fw_;
    std::vector<float> logits_;
    std::vector<int32_t> tokens_, pending_, snap_tokens_;
    bool has_saved_ = false;
    CudaVramTicker vram_tick_;
    backend::ScratchLoan loan_;
    std::vector<uint8_t> lent_host_;  // the cache while it is lent
    size_t lent_rows_ = 0;
    backend::Info info_;
    backend::Stats stats_;
};

}  // namespace

std::unique_ptr<backend::Backend> create(const Mistral3Model& m, const backend::CreateOptions& o) {
    if (o.drafter || !o.feat_layers.empty()) throw std::runtime_error("CUDA mistral3: drafter is not supported");
    if (o.mtp) throw std::runtime_error("CUDA mistral3: MTP is not supported");
    return std::make_unique<Mistral3CudaBackend>(m, o.max_ctx);
}

}  // namespace tona::cuda
