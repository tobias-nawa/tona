// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <string_view>
// Construction and destruction of the Mega backend.
#ifndef _WIN32
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "backends/hip/kernels/mega_ops.h"
#include "backends/hip/models/dflash_validate.h"
#include "backends/hip/platform/cu_mask.h"
#include "backends/hip/platform/gtt.h"
#include "backends/hip/platform/hip_device.h"
#include "backends/hip/runtime/arch_program.h"
#include "backends/hip/runtime/lilicorr_gpu.h"
#include "backends/hip/runtime/mega.h"
#include "backends/hip/runtime/mega_dump.h"
#include "backends/hip/runtime/mega_tap.h"
#include "backends/hip/runtime/mega_util.h"
#include "base/env.h"
#include "base/progress.h"
#include "core/experts/expert_profile.h"
#include "core/memory/priority.h"
#include "cpu/experts/experts.h"
#include "models/rope_yarn.h"

static inline bool has_sub(std::string_view s, std::string_view sub) {
    // NOLINTNEXTLINE(readability-container-contains): HIP compiles as C++20 on WIN32
    return s.find(sub) != std::string_view::npos;
}

namespace tona::gpu {

// TONA_FREE_CUS=n (multiple of 4): n of the GPU's CUs stay with the desktop. The desktop draws on the same GPU; if the
// megakernel occupies all CUs, the driver has to preempt it for every frame, and when that fails it resets the whole
// GPU. When TONA_FREE_CUS is unset, work priority reserves clamp(cus / 8, 2, 4) CUs on GPUs with >= 24 CUs (except
// under TONA_DETERMINISTIC=1). The mask must be set before the HIP runtime starts, hence a constructor that runs before
// main; the CU count therefore comes from the KFD topology (platform/cu_mask.h), not from HIP.
namespace {
int free_cus_for(int cus) {
    const int env_override =
        env::text("TONA_FREE_CUS") ? static_cast<int>(std::max<int64_t>(0, env::integer("TONA_FREE_CUS", 0))) : -1;
    const bool work = backend::priority() == backend::Priority::Work;
    return hip_default_free_cus(cus, work, env_override, env::flag("TONA_DETERMINISTIC"));
}
}  // namespace

int free_cus() { return free_cus_for(first_gpu_cus()); }

namespace {
__attribute__((constructor)) void set_cu_mask() {
    if (env::text("HSA_CU_MASK")) return;
    const int cus = first_gpu_cus();
    const int f = free_cus_for(cus);
    if (f <= 0) return;
    const std::string mask = cu_mask_string(cus, f);
    if (mask.empty()) {
        // Ignoring it silently would leave every CU to the kernel, the case TONA_FREE_CUS exists to prevent
        std::fprintf(stderr, "TONA_FREE_CUS=%d ignored: GPU has %d CUs (KFD topology), no CU mask set\n", f, cus);
        return;
    }
#ifdef _WIN32
    _putenv_s("HSA_CU_MASK", mask.c_str());
#else
    setenv("HSA_CU_MASK", mask.c_str(), 1);
#endif
}
}  // namespace

namespace {

// An out-of-memory error of a host buffer says what to do if the host memory is GTT (limited, gpu/gtt.h)
template <class F>
void with_gtt_hint(F&& f) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        const std::string what = e.what();
        const std::string hint = has_sub(what, "out of memory") ? gtt_full_hint() : std::string();
        if (hint.empty()) throw;
        throw std::runtime_error(what + hint);
    }
}

// Experts per layer as the layer's own tensors have them (the last dimension of its expert matrices; the same in every
// layer unless the model says otherwise, as Bolt's pruned layers do)
backend::ExpertLayout expert_layout_of(const MoeModel& moe) {
    std::vector<uint32_t> n(moe.moe_shape().n_layer);
    for (uint32_t l = 0; l < n.size(); l++) n[l] = (uint32_t)moe.moe_weights(l).up_exps->dims[2];
    return backend::ExpertLayout(std::move(n));
}

}  // namespace

Mega::Mega(const ModelBase& m, MegaOptions opt)
    : MegaExpertData(expert_layout_of(require_moe(m))),
      m_(m),
      moe_(require_moe(m)),
      shape_(moe_.moe_shape()),
      h_(shape_),
      max_ctx_(opt.max_ctx),
      // TONA_EXPERT_SLOTS=N: a fixed count where the option is not given (the server: tests with few slots on a small
      // model)
      slots_(std::min<int>(opt.expert_slots > 0 ? opt.expert_slots : (int)env::integer("TONA_EXPERT_SLOTS", 0),
                           moe_.moe_shape().n_expert)),
      blocks_(opt.blocks),
      int8_(opt.int8),
      feat_layers_(std::move(opt.feat_layers)) {
    try {
        drafter_ = opt.drafter;
        mtp_ = opt.mtp;
        profile_path_ = std::move(opt.profile_path);
        vision_vram_bytes_ = opt.vision_vram_bytes;
        vision_lend_bytes_ = opt.vision_lend_bytes;
        reader_lend_bytes_ = opt.reader_lend_bytes;
        mtp_on_ = (opt.mtp != nullptr || m.mtp_source() == MtpSource::EmbeddedInModel) && !env::flag("TONA_NO_MTP");
        if (h_.ple_ngram) ple_table_ = moe_.ngram_input()->table();
        kernels_ = &kernels_of(m);
        check_shapes();
        init_kernels();
        log_host_memory();
        begin_load_progress();
        with_gtt_hint([&] { build(); });
        dump_.reset();
        with_gtt_hint([&] { warm_experts(); });
        calibrate_cpu_cost();
        drop_page_cache(opt.release_maps);
        init_barrier();
    } catch (...) {
        (void)hipDeviceSynchronize();
        release_device();
        release_host();
        throw;
    }
}

// The kernels assume fixed shapes of the model
void Mega::check_shapes() const {
    if (mtp_ && !mega_route_shape_ok(mtp_->n_expert, mtp_->n_used, BMAX, UMAX))
        throw std::runtime_error("gpu::Mega: the MTP experts do not fit UMAX or the LDS of the routing");
    if (drafter_) {
        check_dflash_flags(*drafter_);
        if (feat_layers_ != drafter_->get_int_array("dflash.target_layers"))
            throw std::runtime_error("gpu::Mega: feat_layers do not match the drafter");
    }
    if (mtp_ && mtp_->rope_base != h_.rope_base && rope::yarn_active(h_.rope_base).factor > 1.0)
        throw std::runtime_error(
            "gpu::Mega: the MTP head has another RoPE base than the model, the YaRN table is shared");
    // 262,144: native context of the model (model card, rope_yarn.h); beyond it the 12 QSA layers rotate by angles
    // they were not trained on
    if (max_ctx_ > (int64_t)rope::YARN_ORIG_CTX && rope::yarn_active(h_.rope_base).factor <= 1.0)
        std::fprintf(
            stderr,
            "warning: --ctx %lld is beyond the native context of 262144 tokens and TONA_ROPE_YARN is off; quality "
            "beyond 262144 is not measured\n",
            (long long)max_ctx_);
    check_arch_shapes(m_, experts_);
}

// Progress: bytes of the source tensors (the experts of the target run separately)
void Mega::begin_load_progress() const {
    double total = 0;
    for (const auto& t : m_.gguf().tensors())
        if (!has_sub(t.name, "_exps")) total += (double)t.bytes;
    if (mtp_)
        for (const auto& t : mtp_->gguf.tensors()) total += (double)t.bytes;
    if (drafter_)
        for (const auto& t : drafter_->tensors()) total += (double)t.bytes;
    progress::begin("Weights into VRAM", total);
}

// Initial contents of the expert caches: the VRAM cache from a profile, the pinned stage in host RAM
void Mega::warm_experts() {
    use_.assign(experts_.total(), 0);
    load_profile();
    if (!profile_.empty() && !fake_experts()) {
        progress::begin("Expert cache in VRAM", h_.n_layer);
        prefill_cache();
    }
    if (cpu_mode_ || (!fake_experts() && (uint32_t)slots_ < experts_.max_experts())) {
        progress::begin("Pinning experts in RAM", h_.n_layer);
        pin_experts();
    }
}

namespace {

// A file mapping that was the source of a hipMemcpy keeps the process exposed to queue evictions while page migration
// invalidates its pages (research/measurements/2026-11-01-slow-decode.md). Removes the mappings nobody reads any
// more: the dense tensors and the output head of the target (head_row reads rows with pread) and the whole MTP file.
// Kept: the experts (the CPU reads the unpinned ones in place) and the embeddings (rows are read on the CPU).
void release_upload_mappings(const Gguf& g, const TensorInfo* const (&keep)[2], const Gguf* mtp) {
    size_t freed = 0;
    for (const auto& t : g.tensors()) {
        const bool kept = has_sub(t.name, "_exps") || &t == keep[0] || &t == keep[1];
        if (!kept) freed += g.release(t);
    }
    if (mtp)
        for (int i = 0; i < mtp->files(); i++) freed += mtp->release_file(i);
    std::fprintf(stderr, "Releasing page cache: %.2f GB of file mappings removed from the address space\n",
                 (double)freed / 1e9);
}

}  // namespace

// Everything now in VRAM leaves the page cache: the experts need the RAM (the CPU computes them from RAM, refilling
// reads from there). From now on the CPU reads only experts, embedding and PLE rows.
void Mega::drop_page_cache(bool release_maps) {
    progress::begin("Releasing page cache");
    if (env::flag("TONA_KEEP_CACHE")) return;
    for (const auto& t : m_.gguf().tensors())
        if (!has_sub(t.name, "_exps") && &t != m_.embedding_table() && &t != ple_table_) m_.gguf().drop(t);
    if (release_maps) {
        const TensorInfo* keep[] = {m_.embedding_table(), ple_table_};
        release_upload_mappings(m_.gguf(), keep, mtp_ ? &mtp_->gguf : nullptr);
    }
}

Mega::~Mega() {
    (void)hipDeviceSynchronize();
    if (env::text("TONA_PREFETCH_STATS") && stats_.prefetch_waits > 0)
        std::fprintf(stderr, "prefetch: %lld settle waits, %lld over 50 ms, %.1f ms mean, %lld experts copied\n",
                     (long long)stats_.prefetch_waits, (long long)stats_.prefetch_slow_waits,
                     1e3 * stats_.prefetch_wait_s / (double)stats_.prefetch_waits, (long long)stats_.prefetched);
    if (cur_slot_ != 0 && cur_slot_ < (int)seq_host_.size()) {
        swap_seq(seq_host_[cur_slot_]);
        swap_seq(seq_host_[0]);
        cur_slot_ = 0;
    }
    report_prediction();
    report_tokhist(stats_);
    write_profile();
    if (const std::string h = d_bar_ ? gap_hist_info() : ""; !h.empty()) std::fprintf(stderr, "%s\n", h.c_str());
    release_device();
    release_host();
}

// TONA_TOKHIST=1: how many tokens use each union expert, per pass width (single-sequence passes, all layers); printed
// every 500 passes (the server does not run the destructor on a signal)
void report_tokhist(const backend::Stats& stats) {
    if (!env::text("TONA_TOKHIST")) return;
    for (int w = 2; w <= 8; w++) {
        int64_t n = 0;
        for (int k = 1; k <= w; k++) n += stats.tokhist[w][k];
        if (n == 0) continue;
        std::fprintf(stderr, "tokhist W=%d experts=%lld", w, (long long)n);
        for (int k = 1; k <= w; k++) std::fprintf(stderr, " %d:%lld", k, (long long)stats.tokhist[w][k]);
        std::fprintf(stderr, "\n");
    }
}

void Mega::report_prediction() const {
    if (pred_n_ <= 0) return;
    std::fprintf(stderr,
                 "Prediction of layer l+1 from x of l: top-10 hit with 10/16/24/32 candidates: %.1f / %.1f / %.1f / "
                 "%.1f %%; misses in the top 24: %.1f %% of %.0f\n",
                 100 * pred_hit_[0] / pred_n_, 100 * pred_hit_[1] / pred_n_, 100 * pred_hit_[2] / pred_n_,
                 100 * pred_hit_[3] / pred_n_, 100 * pred_ms_hit_ / std::max(1.0, pred_ms_n_), pred_ms_n_);
}

// TONA_EXPERT_PROFILE_OUT: at exit the sum of the loaded and the newly counted profile (format:
// backend/expert_profile.h)
void Mega::write_profile() const {
    const char* out = env::text("TONA_EXPERT_PROFILE_OUT");
    if (!out) return;
    std::vector<uint32_t> sum = use_;
    if (profile_.size() == sum.size())
        for (size_t i = 0; i < sum.size(); i++) sum[i] += profile_[i];
    (void)backend::write_expert_profile(out, experts_, sum);
}

namespace {

void destroy_event(hipEvent_t& e) noexcept {
    if (e) {
        (void)hipEventDestroy(e);
        e = nullptr;
    }
}

void destroy_stream(hipStream_t& st) noexcept {
    if (st) {
        (void)hipStreamDestroy(st);
        st = nullptr;
    }
}

template <class T>
void free_dev(T*& p) noexcept {
    if (p) {
        (void)trace::dev_free(p);
        p = nullptr;
    }
}

template <class T>
void free_host(T*& p) noexcept {
    if (p) {
        (void)trace::host_free(p);
        p = nullptr;
    }
}

}  // namespace

void Mega::release_device() noexcept {
    lilicorr_gpu_.reset();
    for (int s = 1; s < (int)seq_host_.size(); s++) free_slot_device(s);
    kv_vmm_.release();
    for (void* p : allocs_)
        if (p) (void)trace::dev_free(p);
    allocs_.clear();
    free_dev(d_ops_), free_dev(d_tasks_), free_dev(d_bar_), free_dev(d_params_), free_dev(d_prof_);
    free_dev(d_dops_), free_dev(d_dtasks_), free_dev(d_dparams_), free_dev(d_arr_);
    free_dev(d_mops_), free_dev(d_mtasks_), free_dev(d_mkops_), free_dev(d_mktasks_), free_dev(d_mparams_);
    free_dev(d_mprof_);
    if (arr_fp_) {
        std::fclose(arr_fp_);
        arr_fp_ = nullptr;
    }
    delete tap_;
    tap_ = nullptr;
    for (hipEvent_t& e : pre_ev_) destroy_event(e);
    pre_ev_.clear();
    for (hipEvent_t& e : pf_ev_) destroy_event(e);
    destroy_event(pf_route_ev_);
    for (hipEvent_t& e : pf_lev_) destroy_event(e);
    destroy_stream(pre_st_);
    destroy_stream(pf_cs_);
}

void Mega::release_host() noexcept {
#ifndef _WIN32
    if (hb_fd_ >= 0) {
        close(hb_fd_);
        hb_fd_ = -1;
    }
#endif
    for (int s = 1; s < (int)seq_host_.size(); s++) free_slot_host(s);
    free_slot0_dynamic_host();
    free_host(fill_), free_host(cpu_io_);
    for (void* p : pin_allocs_)
        if (p) (void)trace::host_free(p);
    pin_allocs_.clear();
    release_registered_host_memory();
    free_host(mtp_pf_e_host_), free_host(pf_host_), free_host(pf_hostc_);
    free_host(staging_), free_host(params_host_), free_host(in_host_), free_host(mbox_host_);
    free_host(dparams_host_), free_host(in2_host_), free_host(mparams_host_), free_host(mtp_in_host_);
}

backend::Info Mega::info() const {
    const int64_t fast = kv_split_.planned() ? kv_split_.fast_ctx(max_ctx_) : (kv_host_ ? 0 : -1);
    backend::Info i;  // every field by name: a field added to Info cannot shift another one
    i.name = hip_arch_name();
    i.vram_bytes = vram_;
    i.pinned_bytes = pin_bytes_;
    i.kv_bytes = kv_bytes_;
    i.kv_host = kv_host_;
    i.expert_slots = slots_;
    i.kv_format = kv_format_;
    i.kv_fast_ctx = fast;
    return i;
}

}  // namespace tona::gpu
