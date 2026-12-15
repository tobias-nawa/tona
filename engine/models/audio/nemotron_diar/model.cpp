// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/nemotron_diar/model.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "models/audio/gguf_validate.h"
#include "models/audio/nemotron_diar/aosc.h"
#include "models/audio/nemotron_diar/encoder_cpu.h"

namespace tona::models::audio::nemotron_diar {

namespace {

constexpr const char* kTag = "nemotron_diar";

int get_int_or(const Gguf& g, const std::string& key, int fallback) {
    return get_checked_int_or(g, kTag, key, fallback);
}

const float* req_f32(const Gguf& g, const std::string& name, uint64_t expected) {
    return req_f32_elems(g, kTag, name, expected);
}

const TensorInfo* req_lin(const Gguf& g, const std::string& name, uint64_t in_d, uint64_t out_d) {
    return req_linear_2d(g, kTag, name, in_d, out_d);
}

std::vector<float> read_opt_f32_vec(const Gguf& g, const std::string& name, size_t expected_elems) {
    if (!g.find(name)) return {};
    const float* ptr = req_f32(g, name, static_cast<uint64_t>(expected_elems));
    return std::vector<float>(ptr, ptr + expected_elems);
}

void validate_model_hparams(const NemotronDiarHparams& hp) {
    // Real Nemotron-3-Diarization uses subsampling=8 and upsample=8; cap at 256 to prevent frame overflow.
    constexpr int kMaxScaleFactor = 256;
    if (!all_positive({hp.d_model, hp.n_heads, hp.n_layers, hp.d_ff, hp.head_d_model, hp.max_speakers,
                       hp.subsampling_factor, hp.upsample_factor, hp.spkcache_len, hp.chunk_len}) ||
        hp.d_model % hp.n_heads != 0 || hp.feat_in != hp.n_mels || hp.upsample_factor > kMaxScaleFactor ||
        hp.subsampling_factor > kMaxScaleFactor ||
        static_cast<int64_t>(hp.upsample_factor) * hp.head_d_model > std::numeric_limits<int>::max()) {
        throw std::runtime_error("nemotron_diar: invalid model dimensions");
    }
    if (!is_finite_in(hp.rotary_fraction, 0.0f, 1.0f) || !is_finite_pos(hp.rope_base) ||
        !is_finite_pos(hp.layer_norm_eps)) {
        throw std::runtime_error("nemotron_diar: invalid encoder RoPE or norm hyperparameters");
    }
}

void validate_stream_hparams(const NemotronDiarHparams& hp) {
    // Real streaming configs use <= 340 frames (~27 s at 80 ms/frame); cap at 65536 to bound cache allocations.
    constexpr int kMaxStreamFrames = 65536;
    if (hp.spkcache_len > kMaxStreamFrames || hp.spkcache_len % hp.max_speakers != 0) {
        throw std::runtime_error("nemotron_diar: spkcache_len must be bounded and divisible by max_speakers");
    }
    if (hp.fifo_len < 0 || hp.fifo_len > kMaxStreamFrames || hp.chunk_len > kMaxStreamFrames ||
        hp.chunk_right_context < 0 || hp.chunk_right_context > kMaxStreamFrames || hp.spkcache_update_period <= 0 ||
        hp.spkcache_update_period > kMaxStreamFrames) {
        throw std::runtime_error("nemotron_diar: invalid streaming window parameters");
    }
}

void validate_aosc_hparams(const NemotronDiarHparams& hp) {
    // Real AOSC boost/rate multipliers are 0.05..1.5; cap at 10.0 to prevent overflow in top-k counts.
    constexpr float kMaxRate = 10.0f;
    const int per_spk_cap = hp.spkcache_len / hp.max_speakers;
    const bool bad_sil = hp.spkcache_sil_frames_per_spk < 0 || hp.spkcache_sil_frames_per_spk > per_spk_cap;
    const bool bad_rates = !is_finite_in(hp.strong_boost_rate, 0.0f, kMaxRate) ||
                           !is_finite_in(hp.weak_boost_rate, 0.0f, kMaxRate) ||
                           !is_finite_in(hp.min_pos_scores_rate, 0.0f, kMaxRate);
    const bool bad_thresh =
        !is_finite_in(hp.pred_score_threshold, 0.0f, 1.0f) || !is_finite_in(hp.scores_boost_latest, 0.0f, kMaxRate) ||
        !is_finite_in(hp.sil_threshold, 0.0f, static_cast<float>(hp.max_speakers)) || hp.max_index < 0;
    if (bad_sil || bad_rates || bad_thresh) {
        throw std::runtime_error("nemotron_diar: invalid AOSC hyperparameters");
    }
}

void validate_hparams(const NemotronDiarHparams& hp, size_t n_tensors) {
    if (!valid_audio_frontend({hp.sample_rate, hp.n_fft, hp.win_length, hp.hop_length, hp.n_mels, hp.pre_emphasis}) ||
        hp.output_hop <= 0 || hp.frame_hop <= 0 || checked_audio_frame_ms(hp.hop_length, 1, hp.sample_rate) <= 0 ||
        checked_audio_frame_ms(hp.output_hop, 1, hp.sample_rate) <= 0) {
        throw std::runtime_error("nemotron_diar: invalid frontend audio hyperparameters");
    }
    validate_model_hparams(hp);
    validate_stream_hparams(hp);
    validate_aosc_hparams(hp);
    if (static_cast<size_t>(hp.n_layers) > n_tensors) {
        throw std::runtime_error("nemotron_diar: layer count exceeds tensor count");
    }
}

NemotronDiarHparams parse_hparams(const Gguf& g) {
    if (g.get_string("general.architecture") != "nemotron3_diar") {
        throw std::runtime_error("nemotron_diar: unexpected general.architecture");
    }
    NemotronDiarHparams hp;
    hp.sample_rate = get_int_or(g, "stt.frontend.sample_rate", 16000);
    hp.n_mels = get_int_or(g, "stt.frontend.num_mels", 128);
    hp.n_fft = get_int_or(g, "stt.frontend.n_fft", 512);
    hp.hop_length = get_int_or(g, "stt.frontend.hop_length", 160);
    hp.win_length = get_int_or(g, "stt.frontend.win_length", 400);
    hp.pre_emphasis = get_float_or(g, "stt.frontend.pre_emphasis", 0.97f);
    hp.hann_symmetric = (get_str_or(g, "stt.frontend.window", "hann_symmetric") != "hann_periodic");

    hp.max_speakers = get_int_or(g, "stt.nemotron3_diar.max_speakers", 8);
    hp.frame_hop = get_int_or(g, "stt.nemotron3_diar.frame_hop", 1280);
    hp.output_hop = get_int_or(g, "stt.nemotron3_diar.output_hop", 160);
    hp.upsample_factor = get_int_or(g, "stt.nemotron3_diar.upsample_factor", 8);
    hp.n_layers = get_int_or(g, "stt.nemotron3_diar.encoder.n_layers", 31);
    hp.d_model = get_int_or(g, "stt.nemotron3_diar.encoder.d_model", 512);
    hp.n_heads = get_int_or(g, "stt.nemotron3_diar.encoder.n_heads", 8);
    hp.d_ff = get_int_or(g, "stt.nemotron3_diar.encoder.d_ff", 2048);
    hp.feat_in = get_int_or(g, "stt.nemotron3_diar.encoder.feat_in", hp.n_mels);
    hp.subsampling_factor = get_int_or(g, "stt.nemotron3_diar.encoder.subsampling_factor", 8);
    hp.rope_base = get_float_or(g, "stt.nemotron3_diar.encoder.rope_base", 10000.0f);
    hp.rotary_fraction = get_float_or(g, "stt.nemotron3_diar.encoder.rotary_fraction", 1.0f);
    hp.layer_norm_eps = get_float_or(g, "stt.nemotron3_diar.encoder.layer_norm_eps", 1e-5f);
    hp.head_d_model = get_int_or(g, "stt.nemotron3_diar.head.d_model", 192);

    hp.spkcache_sil_frames_per_spk = get_int_or(g, "stt.nemotron3_diar.aosc.spkcache_sil_frames_per_spk", 1);
    hp.pred_score_threshold = get_float_or(g, "stt.nemotron3_diar.aosc.pred_score_threshold", 0.25f);
    hp.scores_boost_latest = get_float_or(g, "stt.nemotron3_diar.aosc.scores_boost_latest", 0.05f);
    hp.sil_threshold = get_float_or(g, "stt.nemotron3_diar.aosc.sil_threshold", 0.20f);
    hp.strong_boost_rate = get_float_or(g, "stt.nemotron3_diar.aosc.strong_boost_rate", 0.75f);
    hp.weak_boost_rate = get_float_or(g, "stt.nemotron3_diar.aosc.weak_boost_rate", 1.5f);
    hp.min_pos_scores_rate = get_float_or(g, "stt.nemotron3_diar.aosc.min_pos_scores_rate", 0.5f);
    hp.max_index = get_int_or(g, "stt.nemotron3_diar.aosc.max_index", 99999);

    hp.spkcache_len = get_int_or(g, "stt.nemotron3_diar.stream.spkcache_len", 264);
    hp.fifo_len = get_int_or(g, "stt.nemotron3_diar.stream.fifo_len", 40);
    hp.chunk_len = get_int_or(g, "stt.nemotron3_diar.stream.chunk_len", 340);
    hp.chunk_right_context = get_int_or(g, "stt.nemotron3_diar.stream.chunk_right_context", 40);
    hp.spkcache_update_period = get_int_or(g, "stt.nemotron3_diar.stream.spkcache_update_period", 300);

    validate_hparams(hp, g.tensors().size());
    return hp;
}

NemotronDiarBlockWeights load_block(const Gguf& g, int idx, const NemotronDiarHparams& hp) {
    const std::string p = "enc.blocks." + std::to_string(idx) + ".";
    const auto d = static_cast<uint64_t>(hp.d_model);
    const auto d_ff = static_cast<uint64_t>(hp.d_ff);
    NemotronDiarBlockWeights b;
    b.norm1_w = req_f32(g, p + "norm_1.weight", d);
    b.norm1_b = req_f32(g, p + "norm_1.bias", d);
    b.attn_qkv = req_lin(g, p + "attn.qkv.weight", d, 3 * d);
    b.attn_out_w = req_lin(g, p + "attn.out.weight", d, d);
    b.attn_out_b = req_f32(g, p + "attn.out.bias", d);

    b.norm2_w = req_f32(g, p + "norm_2.weight", d);
    b.norm2_b = req_f32(g, p + "norm_2.bias", d);
    b.ff_in_w = req_lin(g, p + "ff.in.weight", d, d_ff);
    b.ff_in_b = req_f32(g, p + "ff.in.bias", d_ff);
    b.ff_out_w = req_lin(g, p + "ff.out.weight", d_ff, d);
    b.ff_out_b = req_f32(g, p + "ff.out.bias", d);
    return b;
}

// Repacks Conv1d weight [c_out, c_in, kernel] -> [c_out, kernel * c_in] once at load time for im2col + gemm_f32.
std::vector<float> repack_conv1d_weight(const float* src, int c_out, int c_in, int kernel) {
    std::vector<float> dst(static_cast<size_t>(c_out) * kernel * c_in);
    for (int oc = 0; oc < c_out; ++oc) {
        for (int ic = 0; ic < c_in; ++ic) {
            for (int k = 0; k < kernel; ++k) {
                const size_t sidx = (static_cast<size_t>(oc) * c_in + ic) * kernel + k;
                const size_t didx = (static_cast<size_t>(oc) * kernel + k) * c_in + ic;
                dst[didx] = src[sidx];
            }
        }
    }
    return dst;
}

NemotronDiarWeights load_weights(const Gguf& g, const NemotronDiarHparams& hp) {
    NemotronDiarWeights w;
    const auto d = static_cast<uint64_t>(hp.d_model);
    const auto hd = static_cast<uint64_t>(hp.head_d_model);
    const auto up_c = static_cast<uint64_t>(hp.upsample_factor) * hd;
    const auto spk = static_cast<uint64_t>(hp.max_speakers);
    w.frontend_window = read_opt_f32_vec(g, "frontend.window", static_cast<size_t>(hp.win_length));
    const size_t fb_elems = static_cast<size_t>(hp.n_mels) * static_cast<size_t>(hp.n_fft / 2 + 1);
    w.frontend_mel_fb = read_opt_f32_vec(g, "frontend.mel_filterbank", fb_elems);

    const auto stacked = static_cast<uint64_t>(hp.subsampling_factor) * static_cast<uint64_t>(hp.feat_in);
    w.pre_encode_proj = req_lin(g, "enc.pre_encode.proj.weight", stacked, d);
    w.embed_norm_w = req_f32(g, "enc.embed.norm.weight", d);
    w.embed_norm_b = req_f32(g, "enc.embed.norm.bias", d);

    for (int i = 0; i < hp.n_layers; ++i) w.blocks.push_back(load_block(g, i, hp));
    w.final_norm_w = req_f32(g, "enc.final_norm.weight", d);
    w.final_norm_b = req_f32(g, "enc.final_norm.bias", d);

    w.encoder_proj_w = req_lin(g, "diar.encoder_proj.weight", d, hd);
    w.encoder_proj_b = req_f32(g, "diar.encoder_proj.bias", hd);
    const TensorInfo* up_w = req_tensor(g, kTag, "diar.upsample.conv.weight");
    if (up_w->type != 0 || up_w->dims.size() != 3 || up_w->dims[0] == 0 ||
        up_w->dims[0] > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("nemotron_diar: diar.upsample.conv.weight must be non-empty 3D F32");
    }
    if (up_w->dims[1] != hd || up_w->dims[2] != up_c) {
        throw std::runtime_error("nemotron_diar: diar.upsample.conv.weight shape mismatch");
    }
    w.upsample_kernel = static_cast<int>(up_w->dims[0]);
    w.upsample_conv_w_okc = repack_conv1d_weight(reinterpret_cast<const float*>(up_w->data), static_cast<int>(up_c),
                                                 hp.head_d_model, w.upsample_kernel);
    w.upsample_conv_b = req_f32(g, "diar.upsample.conv.bias", up_c);

    w.fc1_w = req_lin(g, "diar.fc1.weight", hd, hd);
    w.fc1_b = req_f32(g, "diar.fc1.bias", hd);
    w.single_spk_head_w = req_lin(g, "diar.single_spk_head.weight", hd, spk);
    w.single_spk_head_b = req_f32(g, "diar.single_spk_head.bias", spk);
    w.sil_emb = req_f32(g, "diar.sil_emb", d);
    return w;
}

}  // namespace

NemotronDiarModel::NemotronDiarModel(std::unique_ptr<Gguf> gguf)
    : gguf_(std::move(gguf)), hp_(parse_hparams(*gguf_)), w_(load_weights(*gguf_, hp_)) {}

std::vector<float> NemotronDiarModel::predict_frame_probs(const float* pcm16k, size_t n_samples, int n_threads,
                                                          int& out_frames_10ms) const {
    out_frames_10ms = 0;
    if (!pcm16k || n_samples == 0) return {};

    // Release full-duration mel spectrogram immediately after pre_encode_cpu before streaming AOSC runs.
    int t_80ms = 0;
    std::vector<float> emb;
    {
        const dsp::MelSpectrogram mel = compute_diar_mel(hp_, w_, pcm16k, n_samples);
        if (mel.n_frames <= 0) return {};
        emb = pre_encode_cpu(hp_, w_, mel, t_80ms, n_threads);
    }
    if (t_80ms <= 0) return {};

    auto forward_fn = [&](const float* seq_emb, int t_total, int head_start, int head_count) {
        return run_encoder_and_head_cpu(hp_, w_, seq_emb, t_total, EncoderHeadSlice{head_start, head_count}, n_threads);
    };
    return run_streaming_aosc(hp_, w_.sil_emb, emb.data(), t_80ms, forward_fn, out_frames_10ms);
}

std::vector<AudioSpeakerSpan> NemotronDiarModel::diarize(const float* pcm16k, size_t n_samples,
                                                         const AudioRunOptions& opts) {
    const int n_threads = resolve_audio_threads(opts.n_threads);
    int n_frames_10ms = 0;
    const std::vector<float> probs = predict_frame_probs(pcm16k, n_samples, n_threads, n_frames_10ms);
    if (n_frames_10ms <= 0) return {};

    HysteresisConfig hcfg;
    hcfg.frame_ms = checked_audio_frame_ms(hp_.output_hop, 1, hp_.sample_rate);
    return extract_speaker_spans(probs.data(), n_frames_10ms, hp_.max_speakers, hcfg);
}

std::unique_ptr<AudioModel> load_nemotron_diar_cpu(std::unique_ptr<Gguf> gguf) {
    return std::make_unique<NemotronDiarModel>(std::move(gguf));
}

}  // namespace tona::models::audio::nemotron_diar
