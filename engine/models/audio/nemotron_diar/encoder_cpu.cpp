// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/nemotron_diar/encoder_cpu.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "cpu/ops/gemm_blocked.h"
#include "cpu/ops/gemm_q8.h"
#include "cpu/ops/norm_act.h"
#include "cpu/team_pool.h"
#include "models/audio/nemotron_diar/simd_cpu.h"

namespace tona::models::audio::nemotron_diar {

namespace {

void add_inplace(float* dst, const float* src, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] += src[i];
}

struct RopeTable {
    int seq_len = 0;
    int head_dim = 0;
    int rot_half = 0;
    std::vector<float> cos_tab;  // [seq_len, rot_half]
    std::vector<float> sin_tab;  // [seq_len, rot_half]
};

RopeTable build_rope_table(int seq_len, int head_dim, float rope_base, float rotary_fraction) {
    RopeTable tab;
    tab.seq_len = seq_len;
    tab.head_dim = head_dim;
    const double frac =
        std::isfinite(rotary_fraction) ? std::clamp(static_cast<double>(rotary_fraction), 0.0, 1.0) : 0.0;
    const double base = (std::isfinite(rope_base) && rope_base > 0.0f) ? static_cast<double>(rope_base) : 10000.0;
    const int rot_dim = std::max(0, std::min(head_dim, static_cast<int>(static_cast<double>(head_dim) * frac) & ~1));
    tab.rot_half = rot_dim / 2;
    tab.cos_tab.resize(static_cast<size_t>(seq_len) * tab.rot_half);
    tab.sin_tab.resize(static_cast<size_t>(seq_len) * tab.rot_half);
    std::vector<double> inv_freq(static_cast<size_t>(tab.rot_half));
    for (int i = 0; i < tab.rot_half; ++i) {
        const double exp = -static_cast<double>(2 * i) / static_cast<double>(rot_dim);
        inv_freq[static_cast<size_t>(i)] = std::pow(base, exp);
    }
    for (int t = 0; t < seq_len; ++t) {
        float* c_row = tab.cos_tab.data() + static_cast<size_t>(t) * tab.rot_half;
        float* s_row = tab.sin_tab.data() + static_cast<size_t>(t) * tab.rot_half;
        for (int i = 0; i < tab.rot_half; ++i) {
            const double ang = static_cast<double>(t) * inv_freq[static_cast<size_t>(i)];
            c_row[i] = static_cast<float>(std::cos(ang));
            s_row[i] = static_cast<float>(std::sin(ang));
        }
    }
    return tab;
}

void apply_rope_neox_scaled(const RopeTable& rope, int t, const float* src, float* dst, float scale) {
    const float* cos_r = rope.cos_tab.data() + static_cast<size_t>(t) * rope.rot_half;
    const float* sin_r = rope.sin_tab.data() + static_cast<size_t>(t) * rope.rot_half;
    for (int i = 0; i < rope.rot_half; ++i) {
        const float x0 = src[i];
        const float x1 = src[i + rope.rot_half];
        dst[i] = (x0 * cos_r[i] - x1 * sin_r[i]) * scale;
        dst[i + rope.rot_half] = (x1 * cos_r[i] + x0 * sin_r[i]) * scale;
    }
    for (int i = rope.rot_half * 2; i < rope.head_dim; ++i) dst[i] = src[i] * scale;
}

struct EncoderScratch {
    std::vector<float> x;
    std::vector<float> normed;
    std::vector<float> qkv;
    std::vector<float> attn_ctx;
    std::vector<float> proj_out;
    std::vector<float> ff_buf;
    cpu::ops::Q8Matrix q8_buf;
};

struct RopeAttnArgs {
    const float* qkv = nullptr;  // [t_total, 3 * d_model]
    float* out = nullptr;        // [t_total, d_model]
    const RopeTable* rope = nullptr;
    int t_total = 0;
    int n_heads = 0;
    int head_dim = 0;
    int n_threads = 1;
};

void run_rope_sdpa_head(const RopeAttnArgs& a, int h) {
    const int t = a.t_total;
    const int d = a.head_dim;
    const int d_model = a.n_heads * d;
    const int qkv_stride = 3 * d_model;
    const int h_off = h * d;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));

    std::vector<float> qh(static_cast<size_t>(t) * d);
    std::vector<float> kh(static_cast<size_t>(t) * d);
    std::vector<float> vh(static_cast<size_t>(t) * d);
    for (int i = 0; i < t; ++i) {
        const float* row = a.qkv + static_cast<size_t>(i) * qkv_stride;
        apply_rope_neox_scaled(*a.rope, i, row + h_off, qh.data() + static_cast<size_t>(i) * d, scale);
        apply_rope_neox_scaled(*a.rope, i, row + d_model + h_off, kh.data() + static_cast<size_t>(i) * d, 1.0f);
        std::copy_n(row + static_cast<size_t>(2) * d_model + h_off, d, vh.data() + static_cast<size_t>(i) * d);
    }

    std::vector<float> scores(static_cast<size_t>(t) * t);
    cpu::ops::gemm_f32_blocked({qh.data(), kh.data(), nullptr, scores.data(), t, d, t, 1, false});
    for (int i = 0; i < t; ++i) {
        detail::softmax_row_inplace(scores.data() + static_cast<size_t>(i) * t, t);
    }
#ifdef TONA_DIAR_AVX2
    if ((d % 16) == 0) {
        detail::pv_matmul_avx2(scores.data(), vh.data(), a.out + h_off, t, d, d_model);
        return;
    }
#endif
    detail::pv_matmul_scalar(scores.data(), vh.data(), a.out + h_off, t, d, d_model);
}

void run_rope_sdpa(const RopeAttnArgs& a) {
    if (a.t_total <= 0 || a.n_heads <= 0) return;
    const int nt = (a.n_threads > 1 && a.n_heads > 1) ? std::min(a.n_threads, a.n_heads) : 1;
    if (nt <= 1) {
        for (int h = 0; h < a.n_heads; ++h) run_rope_sdpa_head(a, h);
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
        team.blocks(a.n_heads, [&](int64_t h) { run_rope_sdpa_head(a, static_cast<int>(h)); });
    });
}

void run_block(const NemotronDiarHparams& hp, const NemotronDiarBlockWeights& blk, const RopeTable& rope, int t_total,
               int n_threads, EncoderScratch& s) {
    const int d = hp.d_model;
    const size_t seq_elems = static_cast<size_t>(t_total) * d;

    detail::layer_norm_parallel(
        {s.x.data(), blk.norm1_w, blk.norm1_b, s.normed.data(), t_total, d, hp.layer_norm_eps, n_threads});
    detail::quantize_f32_to_q8_fast(s.normed.data(), t_total, d, s.q8_buf, n_threads);
    cpu::ops::gemm_q8_0({&s.q8_buf, blk.attn_qkv, nullptr, s.qkv.data(), n_threads, false});

    run_rope_sdpa({s.qkv.data(), s.attn_ctx.data(), &rope, t_total, hp.n_heads, d / hp.n_heads, n_threads});

    detail::quantize_f32_to_q8_fast(s.attn_ctx.data(), t_total, d, s.q8_buf, n_threads);
    cpu::ops::gemm_q8_0({&s.q8_buf, blk.attn_out_w, blk.attn_out_b, s.proj_out.data(), n_threads, false});
    add_inplace(s.x.data(), s.proj_out.data(), seq_elems);

    detail::layer_norm_parallel(
        {s.x.data(), blk.norm2_w, blk.norm2_b, s.normed.data(), t_total, d, hp.layer_norm_eps, n_threads});
    detail::quantize_f32_to_q8_fast(s.normed.data(), t_total, d, s.q8_buf, n_threads);
    cpu::ops::gemm_q8_0({&s.q8_buf, blk.ff_in_w, blk.ff_in_b, s.ff_buf.data(), n_threads, false});
    detail::gelu_erf_parallel(s.ff_buf.data(), static_cast<size_t>(t_total) * hp.d_ff, n_threads);

    detail::quantize_f32_to_q8_fast(s.ff_buf.data(), t_total, hp.d_ff, s.q8_buf, n_threads);
    cpu::ops::gemm_q8_0({&s.q8_buf, blk.ff_out_w, blk.ff_out_b, s.proj_out.data(), n_threads, false});
    add_inplace(s.x.data(), s.proj_out.data(), seq_elems);
}

struct Im2ColSliceArgs {
    const float* proj_slice = nullptr;
    int proj_lo = 0;
    int t_total = 0;
    EncoderHeadSlice slice;
    int c_in = 0;
    int kernel = 3;
};

std::vector<float> im2col_1d_slice(const Im2ColSliceArgs& a) {
    const int pad = a.kernel / 2;
    const int k_cols = a.kernel * a.c_in;
    std::vector<float> col(static_cast<size_t>(a.slice.head_count) * k_cols, 0.0f);
    for (int i = 0; i < a.slice.head_count; ++i) {
        const int t = a.slice.head_start + i;
        float* dst = col.data() + static_cast<size_t>(i) * k_cols;
        for (int k = 0; k < a.kernel; ++k) {
            const int ti = t + k - pad;
            if (ti < 0 || ti >= a.t_total) continue;
            std::copy_n(a.proj_slice + static_cast<size_t>(ti - a.proj_lo) * a.c_in, a.c_in,
                        dst + static_cast<size_t>(k) * a.c_in);
        }
    }
    return col;
}

std::vector<float> run_diar_head(const NemotronDiarHparams& hp, const NemotronDiarWeights& w, const float* enc_out,
                                 int t_total, EncoderHeadSlice slice, int n_threads) {
    const int h_dim = hp.head_d_model;
    const int up_factor = hp.upsample_factor;
    const int64_t up_channels64 = static_cast<int64_t>(up_factor) * static_cast<int64_t>(h_dim);
    const int64_t t_10ms64 = static_cast<int64_t>(slice.head_count) * static_cast<int64_t>(up_factor);
    if (up_channels64 <= 0 || up_channels64 > std::numeric_limits<int>::max() || t_10ms64 <= 0 ||
        t_10ms64 > std::numeric_limits<int>::max()) {
        throw std::runtime_error("nemotron_diar: upsampled head frame count overflows int");
    }
    const int up_channels = static_cast<int>(up_channels64);
    const int t_10ms = static_cast<int>(t_10ms64);
    const int pad = w.upsample_kernel / 2;
    const int proj_lo = std::max(0, slice.head_start - pad);
    const int proj_hi = std::min(t_total, slice.head_start + slice.head_count + pad);
    const int proj_len = proj_hi - proj_lo;

    cpu::ops::Q8Matrix q8;
    std::vector<float> proj(static_cast<size_t>(proj_len) * h_dim);
    detail::quantize_f32_to_q8_fast(enc_out + static_cast<size_t>(proj_lo) * hp.d_model, proj_len, hp.d_model, q8,
                                    n_threads);
    cpu::ops::gemm_q8_0({&q8, w.encoder_proj_w, w.encoder_proj_b, proj.data(), n_threads, false});

    const std::vector<float> col = im2col_1d_slice({proj.data(), proj_lo, t_total, slice, h_dim, w.upsample_kernel});
    std::vector<float> up(static_cast<size_t>(slice.head_count) * up_channels);
    cpu::ops::gemm_f32_blocked({col.data(), w.upsample_conv_w_okc.data(), w.upsample_conv_b, up.data(),
                                slice.head_count, static_cast<int64_t>(w.upsample_kernel) * h_dim, up_channels,
                                n_threads, false});
    cpu::ops::relu_inplace(up.data(), up.size());

    std::vector<float> fc1_out(static_cast<size_t>(t_10ms) * h_dim);
    detail::quantize_f32_to_q8_fast(up.data(), t_10ms, h_dim, q8, n_threads);
    cpu::ops::gemm_q8_0({&q8, w.fc1_w, w.fc1_b, fc1_out.data(), n_threads, false});
    cpu::ops::relu_inplace(fc1_out.data(), fc1_out.size());

    std::vector<float> probs(static_cast<size_t>(t_10ms) * hp.max_speakers);
    detail::quantize_f32_to_q8_fast(fc1_out.data(), t_10ms, h_dim, q8, n_threads);
    cpu::ops::gemm_q8_0({&q8, w.single_spk_head_w, w.single_spk_head_b, probs.data(), n_threads, false});
    for (float& v : probs) v = detail::sigmoid_f32(v);
    return probs;
}

}  // namespace

dsp::MelSpectrogram compute_diar_mel(const NemotronDiarHparams& hp, const NemotronDiarWeights& w, const float* pcm16k,
                                     size_t n_samples) {
    dsp::MelConfig cfg;
    cfg.sample_rate = hp.sample_rate;
    cfg.n_fft = hp.n_fft;
    cfg.win_length = hp.win_length;
    cfg.hop_length = hp.hop_length;
    cfg.n_mels = hp.n_mels;
    cfg.pre_emphasis = hp.pre_emphasis;
    cfg.drop_last_frame = true;
    cfg.pad_mode = dsp::PadMode::Constant;
    cfg.window_kind = hp.hann_symmetric ? dsp::WindowKind::HannSymmetric : dsp::WindowKind::HannPeriodic;
    cfg.normalize = dsp::NormalizeMode::None;
    cfg.custom_window = w.frontend_window;
    cfg.custom_mel_fb = w.frontend_mel_fb;
    return dsp::compute_mel_spectrogram(pcm16k, n_samples, cfg);
}

std::vector<float> pre_encode_cpu(const NemotronDiarHparams& hp, const NemotronDiarWeights& w,
                                  const dsp::MelSpectrogram& mel, int& out_frames_80ms, int n_threads) {
    out_frames_80ms = 0;
    if (mel.n_frames <= 0) return {};

    const int s = hp.subsampling_factor;
    const int n_mels = hp.feat_in;
    const int64_t stacked_dim64 = static_cast<int64_t>(s) * static_cast<int64_t>(n_mels);
    const int64_t t_80ms64 =
        (static_cast<int64_t>(mel.n_frames) + static_cast<int64_t>(s) - 1) / static_cast<int64_t>(s);
    if (stacked_dim64 <= 0 || stacked_dim64 > std::numeric_limits<int>::max() || t_80ms64 <= 0 ||
        t_80ms64 > std::numeric_limits<int>::max()) {
        throw std::runtime_error("nemotron_diar: pre_encode dimensions overflow int");
    }
    const int stacked_dim = static_cast<int>(stacked_dim64);
    const int t_80ms = static_cast<int>(t_80ms64);
    // Stack, project, and layer-norm in bounded chunks (all operations are strictly frame-independent) so transient
    // buffers stay ~3.7 MB instead of ~418 MB on 60-minute audio.
    constexpr int kPreEncodeChunk = 512;
    const int chunk_cap = std::min(t_80ms, kPreEncodeChunk);

    std::vector<float> normed(static_cast<size_t>(t_80ms) * hp.d_model);
    std::vector<float> stacked(static_cast<size_t>(chunk_cap) * stacked_dim);
    std::vector<float> proj(static_cast<size_t>(chunk_cap) * hp.d_model);
    cpu::ops::Q8Matrix q8;

    for (int t0 = 0; t0 < t_80ms; t0 += kPreEncodeChunk) {
        const int count = std::min(kPreEncodeChunk, t_80ms - t0);
        std::fill_n(stacked.data(), static_cast<size_t>(count) * stacked_dim, 0.0f);
        for (int i = 0; i < count; ++i) {
            const int t = t0 + i;
            float* dst = stacked.data() + static_cast<size_t>(i) * stacked_dim;
            for (int k = 0; k < s; ++k) {
                const int mf = t * s + k;
                if (mf >= mel.n_frames) break;
                std::copy_n(mel.data.data() + static_cast<size_t>(mf) * n_mels, n_mels,
                            dst + static_cast<size_t>(k) * n_mels);
            }
        }
        detail::quantize_f32_to_q8_fast(stacked.data(), count, stacked_dim, q8, n_threads);
        cpu::ops::gemm_q8_0({&q8, w.pre_encode_proj, nullptr, proj.data(), n_threads, false});
        detail::layer_norm_parallel({proj.data(), w.embed_norm_w, w.embed_norm_b,
                                     normed.data() + static_cast<size_t>(t0) * hp.d_model, count, hp.d_model,
                                     hp.layer_norm_eps, n_threads});
    }
    out_frames_80ms = t_80ms;
    return normed;
}

std::vector<float> run_encoder_and_head_cpu(const NemotronDiarHparams& hp, const NemotronDiarWeights& w,
                                            const float* seq_emb, int t_total, EncoderHeadSlice slice, int n_threads) {
    if (t_total <= 0 || slice.head_count <= 0) return {};
    const int d = hp.d_model;
    const size_t seq_elems = static_cast<size_t>(t_total) * d;

    EncoderScratch s;
    s.x.assign(seq_emb, seq_emb + seq_elems);
    s.normed.resize(seq_elems);
    s.qkv.resize(static_cast<size_t>(t_total) * 3 * d);
    s.attn_ctx.resize(seq_elems);
    s.proj_out.resize(seq_elems);
    s.ff_buf.resize(static_cast<size_t>(t_total) * hp.d_ff);

    const RopeTable rope = build_rope_table(t_total, d / hp.n_heads, hp.rope_base, hp.rotary_fraction);
    for (int l = 0; l < hp.n_layers; ++l) {
        run_block(hp, w.blocks[static_cast<size_t>(l)], rope, t_total, n_threads, s);
    }

    detail::layer_norm_parallel(
        {s.x.data(), w.final_norm_w, w.final_norm_b, s.normed.data(), t_total, d, hp.layer_norm_eps, n_threads});
    return run_diar_head(hp, w, s.normed.data(), t_total, slice, n_threads);
}

}  // namespace tona::models::audio::nemotron_diar
