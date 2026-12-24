// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kernels/dequant_elem.h"
#include "backends/cuda/kernels/dn_prefill.h"
#include "backends/cuda/kernels/flash_attn_tc.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/prefill_ops.h"
#include "backends/cuda/prefill.h"
#include "backends/cuda/q35_shape_check.h"
#include "backends/cuda/token_check.h"
#include "base/env.h"
#include "core/host_logits.h"

namespace tona::cuda {

namespace {
constexpr int kStageBatch = 8;

size_t align256(size_t v) { return (v + 255) & ~size_t{255}; }

template <typename T>
T* bump(uint8_t* base, size_t& off, size_t bytes) {
    T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
    off += align256(bytes);
    return p;
}

void maybe_flush_wddm_chunk(bool has_watchdog, bool has_nll, bool has_more, cudaStream_t st) {
    if (has_watchdog && !has_nll && has_more) cuda_check(cudaStreamSynchronize(st), "pf wddm chunk flush");
}

}  // namespace

PrefillEngine::PrefillEngine(const Weights& w, const Qwen35Hparams& h, int chunk_size, cudaStream_t st,
                             bool has_watchdog)
    : w_(w), h_(h), chunk_size_(chunk_size), has_watchdog_(has_watchdog) {
    (void)st;
    q35_check_shapes(h_);
    kern::upload_quant_tables();
    flash_tc_ = (env::integer("TONA_CUDA_FLASH_TC", 1) != 0);
    moe_tc_ = (env::integer("TONA_CUDA_MOE_TC", 1) != 0);
    dn_idx_map_.assign(h_.n_layer, 0);
    attn_idx_map_.assign(h_.n_layer, 0);
    uint32_t dn_i = 0, at_i = 0;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        if (w_.layers()[l].kind == Qwen35LayerKind::DeltaNet) {
            dn_idx_map_[l] = dn_i++;
        } else {
            attn_idx_map_[l] = at_i++;
        }
    }
    if (!available()) return;
    for (int i = 0; i < 2; ++i) {
        cuda_check(cudaEventCreateWithFlags(&ev_stage_[i], cudaEventDisableTiming), "pf ev_stage");
        cuda_check(cudaEventCreateWithFlags(&ev_free_[i], cudaEventDisableTiming), "pf ev_free");
        cuda_check(cudaEventCreateWithFlags(&ev_tasks_[i], cudaEventDisableTiming), "pf ev_tasks");
    }
    cuda_check(cudaEventCreateWithFlags(&ev_pre_, cudaEventDisableTiming), "pf ev_pre");
    cuda_check(cudaEventCreateWithFlags(&ev_moe_go_, cudaEventDisableTiming), "pf ev_moe_go");
    for (int i = 0; i < kExpertStreams; ++i) {
        cuda_check(cudaEventCreateWithFlags(&ev_moe_done_[i], cudaEventDisableTiming), "pf ev_moe_done");
    }
    alloc_buffers();
    buckets_.resize(h_.n_expert);
}

PrefillEngine::~PrefillEngine() {
    early_destroy();
    (void)cudaStreamSynchronize(copy_stream_.get());
    for (int i = 0; i < kExpertStreams; ++i) (void)cudaStreamSynchronize(moe_streams_[i].get());
    if (ev_moe_go_) cudaEventDestroy(ev_moe_go_);
    if (ev_pre_) cudaEventDestroy(ev_pre_);
    for (int i = 0; i < kExpertStreams; ++i) {
        if (ev_moe_done_[i]) cudaEventDestroy(ev_moe_done_[i]);
    }
    for (int i = 0; i < 2; ++i) {
        if (ev_stage_[i]) cudaEventDestroy(ev_stage_[i]);
        if (ev_free_[i]) cudaEventDestroy(ev_free_[i]);
        if (ev_tasks_[i]) cudaEventDestroy(ev_tasks_[i]);
    }
}

size_t PrefillEngine::bind_workspace(uint8_t* base) {
    const size_t T = static_cast<size_t>(chunk_size_);
    const size_t d = h_.d;
    const size_t kd = static_cast<size_t>(h_.dn_k_heads) * h_.dn_head_dim;
    const size_t vd = static_cast<size_t>(h_.dn_v_heads) * h_.dn_head_dim;
    const size_t ch = 2 * kd + vd;
    const size_t aq = static_cast<size_t>(h_.n_head) * h_.head_dim;
    const size_t akv = static_cast<size_t>(h_.n_head_kv) * h_.head_dim;
    const size_t moe_out = std::max({d, static_cast<size_t>(h_.expert_ff), static_cast<size_t>(h_.shexp_ff)});
    const size_t max_in =
        std::max({2 * d, vd, aq, static_cast<size_t>(h_.expert_ff), static_cast<size_t>(h_.shexp_ff)});
    const size_t max_w = qwen35_prefill_max_w_elems(h_);
    w_f16_elems_ = max_w;
    a_f16_elems_ = T * max_in;
    y_elems_ = T * moe_out;

    size_t off = 0;
    m_.toks = bump<int32_t>(base, off, T * sizeof(int32_t));
    m_.step = bump<void>(base, off, sizeof(kern::StepParams));
    m_.nan = bump<int>(base, off, sizeof(int));
    m_.H = bump<float>(base, off, T * d * sizeof(float));
    m_.xn_f16 = bump<__half>(base, off, T * d * sizeof(__half));
    m_.w_f16 = bump<__half>(base, off, max_w * sizeof(__half));
    m_.a_f16 = bump<__half>(base, off, T * max_in * sizeof(__half));

    const size_t ph0 = off;
    size_t dn_off = ph0;
    m_.dn_qkv = bump<float>(base, dn_off, T * ch * sizeof(float));
    m_.dn_conv = bump<float>(base, dn_off, T * ch * sizeof(float));
    m_.dn_gate = bump<float>(base, dn_off, T * vd * sizeof(float));
    m_.dn_ba = bump<float>(base, dn_off, T * 2 * h_.dn_v_heads * sizeof(float));

    size_t at_off = ph0;
    m_.at_qfull = bump<float>(base, at_off, T * 2 * aq * sizeof(float));
    m_.at_q = bump<float>(base, at_off, T * aq * sizeof(float));
    m_.at_gate = bump<float>(base, at_off, T * aq * sizeof(float));
    m_.at_k = bump<float>(base, at_off, T * akv * sizeof(float));
    m_.at_v = bump<float>(base, at_off, T * akv * sizeof(float));

    size_t moe_off = ph0;
    const size_t max_nu = T * h_.n_expert_used;
    m_.xn_f32 = bump<float>(base, moe_off, T * d * sizeof(float));
    m_.sh_down = bump<float>(base, moe_off, T * d * sizeof(float));
    m_.moe_acc = bump<int64_t>(base, moe_off, std::max(T * d * sizeof(int64_t), 2 * T * akv * sizeof(float)));
    m_.y0 = bump<float>(base, moe_off, std::max(T * moe_out * sizeof(float), size_t{32} * 4096 * sizeof(float)));
    m_.y1 = bump<float>(base, moe_off, T * moe_out * sizeof(float));
    m_.router = bump<float>(base, moe_off, T * h_.n_expert * sizeof(float));
    m_.exp_ids = bump<int>(base, moe_off, max_nu * sizeof(int));
    m_.exp_w = bump<float>(base, moe_off, max_nu * sizeof(float));
    m_.all_idx = bump<int32_t>(base, moe_off, max_nu * sizeof(int32_t));
    m_.all_w = bump<float>(base, moe_off, max_nu * sizeof(float));
    if (stage_exp_stride_ > 0) {
        m_.stage_raw[0] = bump<uint8_t>(base, moe_off, kStageBatch * stage_exp_stride_);
        m_.stage_raw[1] = bump<uint8_t>(base, moe_off, kStageBatch * stage_exp_stride_);
    }
    return std::max({dn_off, at_off, moe_off});
}

void PrefillEngine::alloc_buffers() {
    if (!w_.resident() && !w_.layers().empty()) {
        size_t max_g = 0, max_u = 0, max_d = 0;
        for (const auto& dl : w_.layers()) {
            max_g = std::max(max_g, static_cast<size_t>(dl.host_exps.gate_eb));
            max_u = std::max(max_u, static_cast<size_t>(dl.host_exps.up_eb));
            max_d = std::max(max_d, static_cast<size_t>(dl.host_exps.down_eb));
        }
        stage_up_off_ = align256(max_g);
        stage_down_off_ = stage_up_off_ + align256(max_u);
        stage_exp_stride_ = stage_down_off_ + align256(max_d);
    }
    const size_t pool_bytes = bind_workspace(nullptr);
    alloc_bytes_ = 0;
    if (!w_.resident() && w_.borrow_arena() && w_.borrow_arena_bytes() >= pool_bytes) {
        borrowed_ = true;
        bind_workspace(w_.borrow_arena());
    } else {
        borrowed_ = false;
        pool_buf_.alloc(pool_bytes);
        alloc_bytes_ += pool_bytes;
        bind_workspace(pool_buf_.as<uint8_t>());
    }
    early_init(pool_bytes);
    const size_t max_assign = static_cast<size_t>(chunk_size_) * h_.n_expert_used;
    h_exp_ids_.alloc(max_assign * sizeof(int));
    h_exp_w_.alloc(max_assign * sizeof(float));
    h_all_idx_.alloc(max_assign * sizeof(int32_t));
    h_all_w_.alloc(max_assign * sizeof(float));
    tasks_cap_ = max_assign / 32 + h_.n_expert + 64;
    h_moe_tasks_.alloc(2 * tasks_cap_ * sizeof(kern::MoeTcTask));
    own_moe_ = env::integer("TONA_CUDA_OWN_MOE", 1) != 0;
    // The activations of the grouped experts live in y0 and y1 (consecutive in the workspace, up to the router)
    if (own_moe_) {
        gx_.init(max_assign, h_.expert_ff, h_.n_expert, m_.y0,
                 static_cast<size_t>(reinterpret_cast<uint8_t*>(m_.router) - reinterpret_cast<uint8_t*>(m_.y0)));
    }
}

void PrefillEngine::gemm_raw(const RawMat& mat, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st) {
    dense_gemm({mat.type, mat.ptr, mat.rb, mat.out_rows, mat.k}, x_f16, y_f32, n_tok, st, m_.w_f16);
}

void PrefillEngine::gemm_mat(const DevMat& mat, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st) {
    gemm_raw({mat.type, mat.ptr(), mat.row_bytes, static_cast<int>(mat.out_rows), static_cast<int>(mat.k)}, x_f16,
             y_f32, n_tok, st);
}

void PrefillEngine::run_deltanet_layer(SeqState& seq, uint32_t l, uint32_t dn_idx, int n_tok, cudaStream_t st) {
    const DevDeltaNet& dn = w_.layers()[l].dn;
    const int kd = static_cast<int>(h_.dn_k_heads * h_.dn_head_dim);
    const int vd = static_cast<int>(h_.dn_v_heads * h_.dn_head_dim);
    const int ch = 2 * kd + vd;
    const int vh = static_cast<int>(h_.dn_v_heads);

    float* beta = m_.dn_ba;
    float* alpha = beta + static_cast<int64_t>(n_tok) * vh;
    gemm_mat(dn.qkv, m_.xn_f16, m_.dn_qkv, n_tok, st);
    gemm_mat(dn.gate, m_.xn_f16, m_.dn_gate, n_tok, st);
    gemm_mat(dn.beta, m_.xn_f16, beta, n_tok, st);
    gemm_mat(dn.alpha, m_.xn_f16, alpha, n_tok, st);
    prof_.mark(st, "dn_gemm_in");

    kern::ConvSiluArgs ca{
        m_.dn_qkv, dn.conv1d.as<float>(), seq.live.dn_conv[dn_idx], m_.dn_conv, ch, static_cast<int>(h_.dn_conv),
        n_tok};
    if (n_tok >= 32) {
        kern::k_dn_conv_silu_batch<<<dim3((ch + 255) / 256, (n_tok + 15) / 16), 256, 0, st>>>(ca);
        kern::k_dn_conv_save_state<<<(ch + 255) / 256, 256, 0, st>>>(ca);
    } else {
        kern::k_dn_conv_silu<<<(ch + 255) / 256, 256, 0, st>>>(ca);
    }

    prof_.mark(st, "dn_conv");
    // Alias q, k, v inside dn_qkv (now dead) and write DeltaNet output into dn_conv (dead after split).
    float* dn_q = m_.dn_qkv;
    float* dn_k = dn_q + static_cast<int64_t>(n_tok) * kd;
    float* dn_v = dn_k + static_cast<int64_t>(n_tok) * kd;
    kern::DnL2Args la{
        m_.dn_conv, dn_q, dn_k, dn_v, kd, vd, static_cast<int>(h_.dn_k_heads), static_cast<int>(h_.dn_head_dim),
        h_.rms_eps};
    const int split_blks = 2 * static_cast<int>(h_.dn_k_heads) + (vd + 127) / 128;
    kern::k_dn_split_l2norm<<<dim3(split_blks, n_tok), 128, 0, st>>>(la);

    float* dn_out = m_.dn_conv;
    kern::DeltaNetArgs dna{dn_q,
                           dn_k,
                           dn_v,
                           m_.dn_gate,
                           beta,
                           alpha,
                           dn.dt_bias.as<float>(),
                           dn.a_log.as<float>(),
                           dn.ssm_norm.as<float>(),
                           seq.live.dn_state[dn_idx],
                           dn_out,
                           static_cast<int>(h_.dn_k_heads),
                           vh,
                           static_cast<int>(h_.dn_head_dim),
                           n_tok,
                           h_.rms_eps};
    if (h_.dn_head_dim == 128) {
        kern::launch_dn_prefill(dna, dn_out, static_cast<size_t>(n_tok) * (ch - vd), st);
        kern::k_dn_norm_gate_batch<<<dim3(vh, n_tok), 128, 0, st>>>(
            {dn_out, m_.dn_gate, dn.ssm_norm.as<float>(), vh, 128, h_.rms_eps, false});
    } else {
        kern::k_deltanet_gen<<<vh, 32, 0, st>>>(dna);
    }

    prof_.mark(st, "dn_delta");
    const int dn_n = n_tok * vd;
    kern::k_f32_to_f16<<<(dn_n + 255) / 256, 256, 0, st>>>(dn_out, m_.a_f16, dn_n);
    gemm_mat(dn.ssm_out, m_.a_f16, m_.dn_qkv, n_tok, st);
    const int rn = n_tok * static_cast<int>(h_.d);
    kern::k_add_residual<<<(rn + 255) / 256, 256, 0, st>>>(m_.H, m_.dn_qkv, rn);
    prof_.mark(st, "dn_gemm_out");
}

void PrefillEngine::run_attn_layer(SeqState& seq, uint32_t l, uint32_t attn_idx, int n_tok, int64_t pos0,
                                   cudaStream_t st) {
    const DevAttn& at = w_.layers()[l].attn;
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    const int hd = static_cast<int>(h_.head_dim);
    const int aq = nh * hd;

    gemm_mat(at.q, m_.xn_f16, m_.at_qfull, n_tok, st);
    gemm_mat(at.k, m_.xn_f16, m_.at_k, n_tok, st);
    gemm_mat(at.v, m_.xn_f16, m_.at_v, n_tok, st);
    prof_.mark(st, "at_gemm_in");

    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(pos0);
    sp.nb = n_tok;
    cuda_check(cudaMemcpyAsync(m_.step, &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "pf attn step");

    kern::AttnPrepArgs pa{m_.at_qfull,
                          m_.at_k,
                          m_.at_v,
                          at.q_norm.as<float>(),
                          at.k_norm.as<float>(),
                          w_.rope_inv_freq(),
                          static_cast<const kern::StepParams*>(m_.step),
                          m_.at_q,
                          m_.at_gate,
                          seq.kv_k[attn_idx].as<__half>(),
                          seq.kv_v[attn_idx].as<__half>(),
                          nh,
                          nkv,
                          hd,
                          static_cast<int>(h_.rope_dims),
                          w_.rope_mscale(),
                          h_.rms_eps};
    bind_kv_cold(seq, attn_idx, pa);
    kern::k_attn_prep_q<<<dim3(nh, n_tok), 256, 0, st>>>(pa);
    kern::k_attn_prep_kv<<<dim3(nkv, n_tok), 256, 0, st>>>(pa);

    prof_.mark(st, "at_prep");
    float* attn_out = m_.at_qfull;  // at_qfull is dead after k_attn_prep_q
    if (hd == 256 && (nh / nkv) <= 32) {
        kern::AttnPrefillArgs afa{m_.at_q,
                                  seq.kv_k[attn_idx].as<__half>(),
                                  seq.kv_v[attn_idx].as<__half>(),
                                  attn_out,
                                  nh,
                                  nkv,
                                  hd,
                                  static_cast<int>(pos0),
                                  n_tok};
        bind_kv_cold(seq, attn_idx, afa);
        if (flash_tc_) {
            kern::launch_gqa_prefill_tc_256(afa, st);
        } else {
            kern::k_gqa_prefill_256<16><<<dim3(n_tok, nkv), (nh / nkv) * 32, 0, st>>>(afa);
        }
    } else {
        kern::AttnDecodeArgs da{m_.at_q,
                                seq.kv_k[attn_idx].as<__half>(),
                                seq.kv_v[attn_idx].as<__half>(),
                                static_cast<const kern::StepParams*>(m_.step),
                                nullptr,
                                nullptr,
                                attn_out,
                                nh,
                                nkv,
                                hd,
                                n_tok};
        bind_kv_cold(seq, attn_idx, da);
        kern::k_gqa_gen<<<dim3(nh, n_tok), 32, 0, st>>>(da);
    }

    prof_.mark(st, "at_flash");
    attn_out_proj(at, attn_out, n_tok, st);
}

void PrefillEngine::attn_out_proj(const DevAttn& at, float* attn_out, int n_tok, cudaStream_t st) {
    const int aq = static_cast<int>(h_.n_head * h_.head_dim);
    const int an = n_tok * aq;
    kern::k_attn_gate<<<(an + 255) / 256, 256, 0, st>>>(attn_out, m_.at_gate, an);
    kern::k_f32_to_f16<<<(an + 255) / 256, 256, 0, st>>>(attn_out, m_.a_f16, an);
    gemm_mat(at.o, m_.a_f16, m_.at_q, n_tok, st);
    const int rn = n_tok * static_cast<int>(h_.d);
    kern::k_add_residual<<<(rn + 255) / 256, 256, 0, st>>>(m_.H, m_.at_q, rn);
    prof_.mark(st, "at_gate_o");
}

void PrefillEngine::run_mtp_kv_batch(int slot, int n_tok, int64_t pos0, MtpEngine& mtp, cudaStream_t st) {
    const DevMtp& dm = w_.mtp();
    const DevAttn& at = dm.layer.attn;
    const int d = static_cast<int>(h_.d);
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    const int hd = static_cast<int>(h_.head_dim);

    kern::MtpInBatchArgs ia{w_.tok_embd().ptr(),
                            w_.tok_embd().type,
                            w_.tok_embd().row_bytes,
                            dm.enorm.as<float>(),
                            dm.hnorm.as<float>(),
                            m_.H,
                            mtp.prefill_h0(slot, pos0),
                            m_.toks,
                            m_.xn_f32,
                            m_.a_f16,
                            d,
                            n_tok,
                            h_.rms_eps};
    kern::k_mtp_in_batch<<<dim3(2, n_tok), 256, 0, st>>>(ia);
    gemm_mat(dm.eh_proj, m_.a_f16, m_.y0, n_tok, st);
    kern::k_rmsnorm_to_f16<<<n_tok, 256, 0, st>>>(m_.y0, dm.layer.attn_norm.as<float>(), m_.xn_f16, nullptr, d,
                                                  h_.rms_eps);
    float* mtp_k = reinterpret_cast<float*>(m_.moe_acc);
    float* mtp_v = mtp_k + static_cast<int64_t>(n_tok) * nkv * hd;
    gemm_mat(at.k, m_.xn_f16, mtp_k, n_tok, st);
    gemm_mat(at.v, m_.xn_f16, mtp_v, n_tok, st);

    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(pos0);
    sp.nb = n_tok;
    cuda_check(cudaMemcpyAsync(m_.step, &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "pf mtp step");
    kern::AttnPrepArgs pa{nullptr,
                          mtp_k,
                          mtp_v,
                          nullptr,
                          at.k_norm.as<float>(),
                          w_.rope_inv_freq(),
                          static_cast<const kern::StepParams*>(m_.step),
                          nullptr,
                          nullptr,
                          mtp.slot_kv_k(slot),
                          mtp.slot_kv_v(slot),
                          nh,
                          nkv,
                          hd,
                          static_cast<int>(h_.rope_dims),
                          w_.rope_mscale(),
                          h_.rms_eps};
    kern::k_attn_prep_kv<<<dim3(nkv, n_tok), 256, 0, st>>>(pa);
    mtp.finish_prefill_kv(slot, pos0 + n_tok, m_.H + static_cast<int64_t>(n_tok - 1) * d, st);
}

void PrefillEngine::compute_chunk_nll(int n_tok, int global_off, int total_n, const int32_t* all_toks,
                                      std::vector<float>& nll, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const int vocab = static_cast<int>(h_.vocab);
    kern::k_rmsnorm_to_f16<<<n_tok, 256, 0, st>>>(m_.H, w_.output_norm().as<float>(), m_.xn_f16, nullptr, d,
                                                  h_.rms_eps);
    // Reuse [m_.xn_f32 .. m_.y0) inside the workspace (dead during NLL, disjoint from m_.y0) to avoid cudaMalloc.
    const size_t avail_f = static_cast<size_t>(m_.y0 - m_.xn_f32);
    const int fit_t = static_cast<int>(avail_f / static_cast<size_t>(vocab));
    const int sub_t = std::min(n_tok, std::max(1, std::min(32, fit_t)));
    DevBuf fallback_logits;
    float* sub_ptr = m_.xn_f32;
    if (fit_t < 1) {
        fallback_logits.alloc(static_cast<size_t>(vocab) * sizeof(float));
        sub_ptr = fallback_logits.as<float>();
    }
    std::vector<float> h_lg(static_cast<size_t>(sub_t) * vocab);
    const int row_tile = 4096;
    for (int t0 = 0; t0 < n_tok; t0 += sub_t) {
        const int nt = std::min(sub_t, n_tok - t0);
        if (global_off + t0 + 1 >= total_n) break;
        for (int r0 = 0; r0 < vocab; r0 += row_tile) {
            const int nr = std::min(row_tile, vocab - r0);
            const RawMat rm{w_.output().type, w_.output().ptr() + static_cast<int64_t>(r0) * w_.output().row_bytes,
                            w_.output().row_bytes, nr, d};
            gemm_raw(rm, m_.xn_f16 + static_cast<int64_t>(t0) * d, m_.y0, nt, st);
            for (int b = 0; b < nt; ++b) {
                cuda_check(cudaMemcpyAsync(sub_ptr + static_cast<int64_t>(b) * vocab + r0,
                                           m_.y0 + static_cast<int64_t>(b) * nr, nr * sizeof(float),
                                           cudaMemcpyDeviceToDevice, st),
                           "pf nll tile");
            }
        }
        cuda_check(cudaMemcpyAsync(h_lg.data(), sub_ptr, static_cast<size_t>(nt) * vocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, st),
                   "pf d2h nll");
        cuda_check(cudaStreamSynchronize(st), "pf sync nll");
        for (int b = 0; b < nt && global_off + t0 + b + 1 < total_n; ++b) {
            nll[global_off + t0 + b] = static_cast<float>(backend::neg_log_p(
                h_lg.data() + static_cast<size_t>(b) * vocab, vocab, all_toks[global_off + t0 + b + 1]));
        }
    }
}

void PrefillEngine::run(const PrefillReq& req, cudaStream_t st) {
    if (req.n <= 0) return;
    SeqState& seq = *req.seq;
    if (seq.pending_nb != 0) throw std::logic_error("CUDA prefill: uncommitted pass");
    check_token_ids(req.tokens, req.n, h_.vocab, "CUDA prefill");
    early_begin(req);
    const int d = static_cast<int>(h_.d);
    if (req.nll) req.nll->assign(req.n > 1 ? req.n - 1 : 0, 0.0f);

    for (int off = 0; off < req.n; off += chunk_size_) {
        stop_prefill_if_asked(req.stop, st, "pf abort sync");
        const int nt = std::min(chunk_size_, req.n - off);
        const int64_t pos0 = seq.pos;
        early_after_ = std::min(chunk_size_, req.n - off - nt);
        prof_.begin_pass(st);
        cuda_check(cudaMemcpyAsync(m_.toks, req.tokens + off, static_cast<size_t>(nt) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st),
                   "pf toks");
        kern::k_embed_batch<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(
            {w_.tok_embd().ptr(), w_.tok_embd().type, w_.tok_embd().row_bytes, d, m_.toks, nt, m_.H});
        for (uint32_t l = 0; l < h_.n_layer; ++l) {
            kern::k_rmsnorm_to_f16<<<nt, 256, 0, st>>>(m_.H, w_.layers()[l].attn_norm.as<float>(), m_.xn_f16, nullptr,
                                                       d, h_.rms_eps);
            prof_.mark(st, "norm");
            if (w_.layers()[l].kind == Qwen35LayerKind::DeltaNet) {
                run_deltanet_layer(seq, l, dn_idx_map_[l], nt, st);
            } else {
                run_attn_layer(seq, l, attn_idx_map_[l], nt, pos0, st);
            }
            kern::k_rmsnorm_to_f16<<<nt, 256, 0, st>>>(m_.H, w_.layers()[l].post_attn_norm.as<float>(), m_.xn_f16,
                                                       m_.xn_f32, d, h_.rms_eps);
            prof_.mark(st, "norm");
            run_moe_layer(l, nt, req.offload, st);
        }
        if (req.mtp) run_mtp_kv_batch(req.slot, nt, pos0, *req.mtp, st);
        if (req.nll) compute_chunk_nll(nt, off, req.n, req.tokens, *req.nll, st);
        maybe_flush_wddm_chunk(has_watchdog_, req.nll != nullptr, off + nt < req.n, st);
        prof_.end_pass(st, nt);
        for (int i = 0; i < nt; ++i) seq.tokens.push_back(req.tokens[off + i]);
        seq.pos += nt;
    }
    cuda_check(cudaStreamSynchronize(st), "pf finish");
    prof_.report(("n=" + std::to_string(req.n)).c_str());
    early_report();
}

}  // namespace tona::cuda
