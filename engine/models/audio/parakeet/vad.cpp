// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/parakeet/vad.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "models/audio/dsp/mel.h"
#include "models/audio/ops/conv.h"
#include "models/audio/ops/gemm_f16.h"
#include "models/audio/ops/norm_act.h"
#include "models/audio/parakeet/encoder_cpu.h"

namespace tona::models::audio::parakeet {

namespace {

dsp::MelConfig make_vad_mel_config(const ParakeetHparams& hp) {
    dsp::MelConfig cfg;
    cfg.sample_rate = hp.sample_rate;
    cfg.n_fft = hp.n_fft;
    cfg.win_length = hp.win_length;
    cfg.hop_length = hp.hop_length;
    cfg.n_mels = hp.n_mels;
    cfg.f_min = hp.f_min;
    cfg.f_max = hp.f_max;
    cfg.pre_emphasis = hp.pre_emphasis;
    cfg.drop_last_frame = true;
    cfg.pad_mode = dsp::PadMode::Reflect;
    cfg.window_kind = dsp::WindowKind::HannPeriodic;
    cfg.normalize = dsp::NormalizeMode::PerFeature;
    return cfg;
}

// Finds the best pause frame in [min_f, max_f] by locating the lowest-probability contiguous silence run.
int choose_split_frame(const std::vector<float>& probs, int start_f, int min_f, int max_f, const ParakeetHparams& hp) {
    const int n = static_cast<int>(probs.size());
    const int lo = std::clamp(min_f, start_f + 1, n - 1);
    const int hi = std::clamp(max_f, lo, n - 1);
    const double frame_s = static_cast<double>(hp.hop_length * hp.subsampling_factor) / hp.sample_rate;
    const int min_pause_frames = std::max(1, static_cast<int>(std::round(hp.min_pause_s / frame_s)));

    // Prefer the latest pause run of length >= min_pause_frames in [lo, hi] so segments stay close to max_segment_s.
    int best_frame = -1;
    int run_len = 0;
    int run_start = lo;
    for (int f = lo; f <= hi; ++f) {
        if (probs[static_cast<size_t>(f)] < hp.vad_threshold) {
            if (run_len == 0) run_start = f;
            ++run_len;
        } else {
            if (run_len >= min_pause_frames) best_frame = run_start + run_len / 2;
            run_len = 0;
        }
    }
    if (run_len >= min_pause_frames) best_frame = run_start + run_len / 2;
    if (best_frame >= 0) return best_frame;

    // Fallback: minimum speech probability frame in the second half of the window.
    const int search_lo = std::max(lo, start_f + (hi - start_f) / 2);
    int min_idx = hi;
    float min_p = probs[static_cast<size_t>(hi)];
    for (int f = search_lo; f <= hi; ++f) {
        if (probs[static_cast<size_t>(f)] < min_p) {
            min_p = probs[static_cast<size_t>(f)];
            min_idx = f;
        }
    }
    return min_idx;
}

std::vector<SampleSpan> fixed_window_spans(size_t n_samples, size_t max_samples) {
    max_samples = std::max<size_t>(1, max_samples);
    std::vector<SampleSpan> spans;
    for (size_t s = 0; s < n_samples; s += max_samples) {
        spans.push_back(SampleSpan{s, std::min(n_samples, s + max_samples)});
    }
    return spans;
}

}  // namespace

std::vector<float> run_vad_head(const ParakeetHparams& hp, const ParakeetWeights& w, const float* sub_out, int t_sub,
                                int n_threads) {
    if (!hp.has_vad || t_sub <= 0) return {};
    const int h = hp.vad_hidden;
    std::vector<float> proj(static_cast<size_t>(t_sub) * static_cast<size_t>(h));
    ops::gemm_f32(
        ops::GemmF32Args{sub_out, w.vad_proj_w, w.vad_proj_b, proj.data(), t_sub, hp.d_model, h, n_threads, false});
    ops::silu_inplace(proj.data(), proj.size());

    std::vector<float> ctx(static_cast<size_t>(t_sub) * static_cast<size_t>(h));
    const bool ctx_pk = !w.vad_ctx_w_packed.empty();
    ops::conv1d_f32(ops::Conv1dArgs{proj.data(), ctx_pk ? w.vad_ctx_w_packed.data() : w.vad_ctx_w, w.vad_ctx_b,
                                    ctx.data(), t_sub, h, h, hp.vad_ctx_kernel, 1, hp.vad_ctx_kernel / 2, 1, nullptr,
                                    n_threads, ctx_pk});
    ops::silu_inplace(ctx.data(), ctx.size());

    std::vector<float> probs(static_cast<size_t>(t_sub));
    const float bias = w.vad_out_b[0];
    for (int t = 0; t < t_sub; ++t) {
        const float* row = ctx.data() + static_cast<size_t>(t) * h;
        float logit = bias;
        for (int i = 0; i < h; ++i) logit += row[i] * w.vad_out_w[i];
        probs[static_cast<size_t>(t)] = 1.0f / (1.0f + std::exp(-logit));
    }
    return probs;
}

std::vector<SampleSpan> segment_long_audio(const ParakeetHparams& hp, const ParakeetWeights& w, const float* pcm16k,
                                           size_t n_samples, int n_threads) {
    const size_t max_samples =
        std::max<size_t>(1, static_cast<size_t>(hp.max_segment_s * static_cast<float>(hp.sample_rate)));
    if (n_samples <= max_samples) return {SampleSpan{0, n_samples}};
    if (!hp.has_vad) return fixed_window_spans(n_samples, max_samples);

    const size_t block_samples = std::max(max_samples, static_cast<size_t>(hp.scan_block_s * hp.sample_rate));
    const size_t samples_per_frame = static_cast<size_t>(hp.hop_length) * hp.subsampling_factor;
    const int max_frames = std::max(1, static_cast<int>(max_samples / samples_per_frame));
    const int min_frames =
        std::max(1, static_cast<int>(static_cast<size_t>(hp.min_segment_s * hp.sample_rate) / samples_per_frame));
    const dsp::MelConfig mel_cfg = make_vad_mel_config(hp);

    std::vector<SampleSpan> spans;
    size_t cursor = 0;
    while (cursor < n_samples) {
        const size_t remain = n_samples - cursor;
        if (remain <= max_samples) {
            spans.push_back(SampleSpan{cursor, n_samples});
            break;
        }
        const size_t scan_len = std::min(remain, block_samples);
        const dsp::MelSpectrogram mel = dsp::compute_mel_spectrogram(pcm16k + cursor, scan_len, mel_cfg);
        int t_sub = 0;
        const std::vector<float> sub = run_subsampler_cpu(hp, w, mel, t_sub, n_threads);
        const std::vector<float> probs = run_vad_head(hp, w, sub.data(), t_sub, n_threads);

        int f_start = 0;
        while (f_start < t_sub) {
            const size_t abs_start = cursor + static_cast<size_t>(f_start) * samples_per_frame;
            if (abs_start >= n_samples) break;
            if (n_samples - abs_start <= max_samples) {
                spans.push_back(SampleSpan{abs_start, n_samples});
                cursor = n_samples;
                break;
            }
            if (t_sub - f_start <= max_frames) {
                if (f_start == 0 || scan_len == remain) {
                    const size_t abs_end = std::min(abs_start + max_samples, n_samples);
                    spans.push_back(SampleSpan{abs_start, abs_end});
                    cursor = abs_end;
                } else {
                    cursor = abs_start;
                }
                break;
            }
            const int cut = choose_split_frame(probs, f_start, f_start + min_frames, f_start + max_frames, hp);
            const size_t abs_end = std::min(n_samples, cursor + static_cast<size_t>(cut) * samples_per_frame);
            spans.push_back(SampleSpan{abs_start, abs_end});
            f_start = cut;
        }
        if (cursor < n_samples && f_start >= t_sub) {
            cursor += scan_len;
        }
    }
    return spans;
}

}  // namespace tona::models::audio::parakeet
