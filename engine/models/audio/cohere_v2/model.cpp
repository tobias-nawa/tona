// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/cohere_v2/model.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "models/audio/cohere_v2/chunker.h"
#include "models/audio/cohere_v2/decoder_cpu.h"
#include "models/audio/cohere_v2/encoder_cpu.h"
#include "models/audio/cohere_v2/timestamps.h"
#include "models/audio/dsp/mel.h"
#include "models/audio/gguf_validate.h"

namespace tona::models::audio::cohere_v2 {

namespace {

constexpr const char* kTag = "cohere_v2";

int get_int_or(const Gguf& g, const std::string& key, int fallback) {
    return get_checked_int_or(g, kTag, key, fallback);
}

std::vector<int32_t> get_i32_array_or(const Gguf& g, const std::string& key) {
    return get_checked_i32_array_or(g, kTag, key);
}

const float* req_f32(const Gguf& g, const std::string& name, uint64_t expected) {
    return req_f32_elems(g, kTag, name, expected);
}

const TensorInfo* req_lin(const Gguf& g, const std::string& name, uint64_t in_d, uint64_t out_d) {
    return req_linear_2d(g, kTag, name, in_d, out_d);
}

void parse_prompt_tables(const Gguf& g, CohereHparams& hp) {
    if (const auto pref = get_i32_array_or(g, "stt.cohere_v2.prompt.prefix_token_ids"); !pref.empty()) {
        hp.prefix_token_ids = pref;
    }
    const auto langs = get_str_array_or(g, "stt.cohere_v2.prompt.languages");
    const auto lang_ids = get_i32_array_or(g, "stt.cohere_v2.prompt.language_token_ids");
    const size_t n_lang = std::min(langs.size(), lang_ids.size());
    for (size_t i = 0; i < n_lang; ++i) {
        hp.language_to_id[langs[i]] = lang_ids[i];
        hp.id_to_language[lang_ids[i]] = langs[i];
    }
    hp.auto_language_token_id = get_int_or(g, "stt.cohere_v2.prompt.auto_language_token_id", 21);

    const std::string def_style = get_str_or(g, "stt.cohere_v2.prompt.default_transcript_style", "verbatim");
    const auto styles = get_str_array_or(g, "stt.cohere_v2.prompt.transcript_styles");
    const auto style_ids = get_i32_array_or(g, "stt.cohere_v2.prompt.transcript_style_token_ids");
    for (size_t i = 0; i < std::min(styles.size(), style_ids.size()); ++i) {
        if (styles[i] == def_style) hp.default_style_token_id = style_ids[i];
    }
    if (const auto no_sp = get_str_array_or(g, "stt.cohere_v2.no_space_languages"); !no_sp.empty()) {
        hp.no_space_languages.clear();
        for (const auto& l : no_sp) hp.no_space_languages.insert(l);
    }
}

bool is_odd(int v) { return (v & 1) == 1; }

bool is_even(int v) { return (v & 1) == 0; }

void validate_encoder_hparams(const CohereHparams& hp) {
    if (!all_positive({hp.enc_n_layers, hp.enc_d_model, hp.enc_n_heads, hp.enc_head_dim, hp.enc_d_ff, hp.conv_kernel,
                       hp.subsampling_factor, hp.subsampling_channels}) ||
        hp.subsampling_factor != 8 || static_cast<int64_t>(hp.enc_n_heads) * hp.enc_head_dim != hp.enc_d_model ||
        !is_even(hp.enc_head_dim) || !is_odd(hp.conv_kernel)) {
        throw std::runtime_error("cohere_v2: invalid encoder dimensions");
    }
    // Conformer macaron uses 0.5x FFN residual scaling; cap at 10.0 to reject corrupt metadata.
    constexpr float kMaxResidualScale = 10.0f;
    if (!is_finite_in(hp.ffn_residual_scale, 0.0f, kMaxResidualScale) || !is_finite_pos(hp.enc_rms_eps) ||
        !is_finite_pos(hp.enc_rope_theta) || !is_finite_pos(hp.conv_bn_eps)) {
        throw std::runtime_error("cohere_v2: invalid encoder hyperparameters");
    }
}

void validate_decoder_hparams(const CohereHparams& hp) {
    if (!all_positive({hp.dec_n_layers, hp.dec_d_model, hp.dec_n_heads, hp.dec_n_kv_heads, hp.dec_head_dim,
                       hp.dec_cross_n_heads, hp.dec_d_ff, hp.vocab_size}) ||
        static_cast<int64_t>(hp.dec_n_heads) * hp.dec_head_dim != hp.dec_d_model ||
        static_cast<int64_t>(hp.dec_cross_n_heads) * hp.dec_head_dim != hp.dec_d_model ||
        hp.dec_n_heads % hp.dec_n_kv_heads != 0 || !is_even(hp.dec_head_dim)) {
        throw std::runtime_error("cohere_v2: invalid decoder dimensions");
    }
    // Real Cohere V2 models use max_length in 512..4096; cap at 16384 to prevent KV cache OOM.
    constexpr int kMaxDecodeLength = 16384;
    if (hp.max_length <= 0 || hp.max_length > kMaxDecodeLength || !is_finite_pos(hp.dec_rms_eps) ||
        !is_finite_pos(hp.dec_rope_theta)) {
        throw std::runtime_error("cohere_v2: invalid decoder hyperparameters");
    }
}

void validate_chunker_hparams(const CohereHparams& hp) {
    // Bound max_audio_clip_s to [0.1 s, INT_MAX samples] (~37.3 h at 16 kHz) so llround/size_t cannot overflow.
    constexpr double kMaxClipSamples = static_cast<double>(std::numeric_limits<int>::max());
    const double min_clip_samples = std::max(1.0, static_cast<double>(hp.sample_rate) / 10.0);
    const double clip_samples = static_cast<double>(hp.max_audio_clip_s) * static_cast<double>(hp.sample_rate);
    const bool bad_clip = !std::isfinite(hp.max_audio_clip_s) || hp.max_audio_clip_s <= 0.0f ||
                          clip_samples < min_clip_samples || clip_samples > kMaxClipSamples;
    const bool bad_overlap = !std::isfinite(hp.overlap_s) || hp.overlap_s < 0.0f || hp.overlap_s >= hp.max_audio_clip_s;
    const bool bad_win =
        hp.energy_window_samples <= 0 || hp.energy_window_samples > std::numeric_limits<int>::max() / 2;
    if (bad_clip || bad_overlap || bad_win) {
        throw std::runtime_error("cohere_v2: invalid chunker hyperparameters");
    }
}

void validate_boundary_hparams(const CohereHparams& hp) {
    // Real Cohere V2 boundary heads use small dilations (1..8); cap at 4096 and ensure padded span fits in int.
    constexpr int kMaxBoundaryDilation = 4096;
    const bool bad_dil = std::any_of(hp.ts_boundary_dilations.begin(), hp.ts_boundary_dilations.end(), [&](int d) {
        return d <= 0 || d > kMaxBoundaryDilation ||
               (static_cast<int64_t>(hp.ts_boundary_kernel) - 1) * d > std::numeric_limits<int>::max() / 2;
    });
    if (hp.ts_boundary_layer < 0 ||
        !all_positive(
            {hp.ts_boundary_hidden, hp.ts_boundary_kernel, hp.ts_boundary_mel_kernel, hp.ts_boundary_gn_groups}) ||
        !is_odd(hp.ts_boundary_kernel) || !is_odd(hp.ts_boundary_mel_kernel) ||
        hp.ts_boundary_hidden % hp.ts_boundary_gn_groups != 0 || bad_dil) {
        throw std::runtime_error("cohere_v2: invalid boundary timestamp hyperparameters");
    }
}

void validate_timestamp_hparams(const CohereHparams& hp) {
    // Real Cohere V2 models use subsampling=8, window_frames=48, min_duration_frames=6; cap at 4096.
    constexpr int kMaxTsFrames = 4096;
    if (!is_in_range(hp.ts_subsampling_factor, 1, kMaxTsFrames) || !is_in_range(hp.ts_window_frames, 0, kMaxTsFrames) ||
        !is_in_range(hp.ts_min_duration_frames, 0, kMaxTsFrames) || !std::isfinite(hp.ts_penalty) ||
        hp.ts_penalty < 0.0f || !is_finite_pos(hp.ts_boundary_gn_eps)) {
        throw std::runtime_error("cohere_v2: invalid timestamp hyperparameters");
    }
    if (hp.has_ctc && (hp.ts_ctc_layer < 0 || hp.ts_ctc_n_classes <= 0 ||
                       !is_in_range(hp.ts_ctc_blank_id, 0, hp.ts_ctc_n_classes - 1))) {
        throw std::runtime_error("cohere_v2: invalid CTC timestamp hyperparameters");
    }
    if (hp.has_boundary) validate_boundary_hparams(hp);
}

void validate_hparams(const CohereHparams& hp, size_t n_tensors) {
    if (!valid_audio_frontend({hp.sample_rate, hp.n_fft, hp.win_length, hp.hop_length, hp.n_mels, hp.pre_emphasis}) ||
        checked_audio_frame_ms(hp.hop_length, 1, hp.sample_rate) <= 0 ||
        !valid_mel_freq_range(hp.sample_rate, hp.f_min, hp.f_max) || !is_finite_pos(hp.log_zero_guard) ||
        !is_finite_pos(hp.normalize_eps)) {
        throw std::runtime_error("cohere_v2: invalid frontend audio hyperparameters");
    }
    validate_encoder_hparams(hp);
    validate_decoder_hparams(hp);
    validate_chunker_hparams(hp);
    validate_timestamp_hparams(hp);
    if (static_cast<size_t>(hp.enc_n_layers) > n_tensors || static_cast<size_t>(hp.dec_n_layers) > n_tensors) {
        throw std::runtime_error("cohere_v2: layer count exceeds tensor count");
    }
}

CohereHparams parse_hparams(const Gguf& g) {
    if (g.get_string("general.architecture") != "cohere_v2") {
        throw std::runtime_error("cohere_v2: unexpected general.architecture");
    }
    CohereHparams hp;
    hp.sample_rate = get_int_or(g, "stt.frontend.sample_rate", 16000);
    hp.n_fft = get_int_or(g, "stt.frontend.n_fft", 512);
    hp.win_length = get_int_or(g, "stt.frontend.win_length", 400);
    hp.hop_length = get_int_or(g, "stt.frontend.hop_length", 160);
    hp.n_mels = get_int_or(g, "stt.frontend.num_mels", 128);
    hp.pre_emphasis = get_float_or(g, "stt.frontend.pre_emphasis", 0.97f);
    hp.f_min = get_float_or(g, "stt.frontend.f_min", 0.0f);
    hp.f_max = get_float_or(g, "stt.frontend.f_max", 8000.0f);
    hp.log_zero_guard = get_float_or(g, "stt.cohere_v2.frontend.log_zero_guard", 5.960464477539063e-08f);
    hp.normalize_eps = get_float_or(g, "stt.cohere_v2.frontend.normalize_eps", 1e-5f);

    hp.enc_n_layers = get_int_or(g, "stt.cohere_v2.encoder.n_layers", 48);
    hp.enc_d_model = get_int_or(g, "stt.cohere_v2.encoder.d_model", 1280);
    hp.enc_n_heads = get_int_or(g, "stt.cohere_v2.encoder.n_heads", 8);
    hp.enc_head_dim = get_int_or(g, "stt.cohere_v2.encoder.head_dim", hp.enc_d_model / std::max(1, hp.enc_n_heads));
    hp.enc_d_ff = get_int_or(g, "stt.cohere_v2.encoder.d_ff", 3840);
    hp.ffn_residual_scale = get_float_or(g, "stt.cohere_v2.encoder.ffn_residual_scale", 0.5f);
    hp.enc_rms_eps = get_float_or(g, "stt.cohere_v2.encoder.rms_norm_eps", 2.44140625e-10f);
    hp.enc_rope_theta = get_float_or(g, "stt.cohere_v2.encoder.rope_theta", 10000.0f);
    hp.conv_kernel = get_int_or(g, "stt.cohere_v2.encoder.conv_kernel", 9);
    hp.conv_bn_eps = get_float_or(g, "stt.cohere_v2.encoder.conv_bn_eps", 1e-5f);
    hp.subsampling_factor = get_int_or(g, "stt.cohere_v2.encoder.subsampling_factor", 8);
    hp.subsampling_channels = get_int_or(g, "stt.cohere_v2.encoder.subsampling_channels", 256);

    hp.dec_n_layers = get_int_or(g, "stt.cohere_v2.decoder.n_layers", 8);
    hp.dec_d_model = get_int_or(g, "stt.cohere_v2.decoder.d_model", 1024);
    hp.dec_n_heads = get_int_or(g, "stt.cohere_v2.decoder.n_heads", 8);
    hp.dec_n_kv_heads = get_int_or(g, "stt.cohere_v2.decoder.n_kv_heads", 4);
    hp.dec_head_dim = get_int_or(g, "stt.cohere_v2.decoder.head_dim", hp.dec_d_model / std::max(1, hp.dec_n_heads));
    hp.dec_cross_n_heads = get_int_or(g, "stt.cohere_v2.decoder.cross_n_heads", hp.dec_n_heads);
    hp.dec_d_ff = get_int_or(g, "stt.cohere_v2.decoder.d_ff", 3072);
    hp.dec_rms_eps = get_float_or(g, "stt.cohere_v2.decoder.rms_norm_eps", 2.44140625e-10f);
    hp.dec_rope_theta = get_float_or(g, "stt.cohere_v2.decoder.rope_theta", 10000.0f);
    hp.vocab_size = get_int_or(g, "stt.cohere_v2.decoder.vocab_size", 16384);
    hp.eos_token_id = get_int_or(g, "tokenizer.ggml.eos_token_id", 3);
    hp.unk_token_id = get_int_or(g, "tokenizer.ggml.unknown_token_id", 0);
    hp.max_length = get_int_or(g, "stt.cohere_v2.generation.max_length", 512);

    parse_prompt_tables(g, hp);

    hp.max_audio_clip_s = get_float_or(g, "stt.cohere_v2.chunk.max_audio_clip_s", 35.0f);
    hp.overlap_s = get_float_or(g, "stt.cohere_v2.chunk.overlap_s", 5.0f);
    hp.energy_window_samples = get_int_or(g, "stt.cohere_v2.chunk.energy_window_samples", 1600);

    hp.has_ctc = (g.find("ts.ctc.weight") != nullptr);
    hp.ts_ctc_layer = get_int_or(g, "stt.cohere_v2.ts.ctc.layer", 8);
    hp.ts_ctc_n_classes = get_int_or(g, "stt.cohere_v2.ts.ctc.n_classes", 14965);
    hp.ts_ctc_blank_id =
        get_int_or(g, "stt.cohere_v2.ctc.blank_id", (hp.ts_ctc_n_classes > 0) ? (hp.ts_ctc_n_classes - 1) : -1);

    hp.has_boundary = (g.find("ts.boundary.enc_proj.weight") != nullptr);
    hp.ts_boundary_layer = get_int_or(g, "stt.cohere_v2.ts.boundary.layer", 24);
    hp.ts_boundary_hidden = get_int_or(g, "stt.cohere_v2.ts.boundary.hidden_size", 256);
    hp.ts_boundary_kernel = get_int_or(g, "stt.cohere_v2.ts.boundary.kernel_size", 5);
    if (const auto dils = get_i32_array_or(g, "stt.cohere_v2.ts.boundary.dilations"); !dils.empty()) {
        hp.ts_boundary_dilations.assign(dils.begin(), dils.end());
    }
    hp.ts_boundary_mel_kernel = get_int_or(g, "stt.cohere_v2.ts.boundary.mel_proj_kernel", 5);
    hp.ts_boundary_gn_groups = get_int_or(g, "stt.cohere_v2.ts.boundary.group_norm_groups", 1);
    hp.ts_boundary_gn_eps = get_float_or(g, "stt.cohere_v2.ts.boundary.group_norm_eps", 1e-5f);
    hp.ts_subsampling_factor = get_int_or(g, "stt.cohere_v2.ts.subsampling_factor", 8);
    hp.ts_window_frames = get_int_or(g, "stt.cohere_v2.ts.window_frames", 48);
    hp.ts_penalty = get_float_or(g, "stt.cohere_v2.ts.penalty", 0.05f);
    hp.ts_min_duration_frames = get_int_or(g, "stt.cohere_v2.ts.min_duration_frames", 6);
    validate_hparams(hp, g.tensors().size());
    return hp;
}

CohereEncBlockWeights load_enc_block(const Gguf& g, int idx, const CohereHparams& hp) {
    const std::string p = "enc.blocks." + std::to_string(idx) + ".";
    const auto d = static_cast<uint64_t>(hp.enc_d_model);
    const auto d_ff = static_cast<uint64_t>(hp.enc_d_ff);
    const auto hd = static_cast<uint64_t>(hp.enc_head_dim);
    const auto ck = static_cast<uint64_t>(hp.conv_kernel);
    CohereEncBlockWeights b;
    b.norm_ff1_w = req_f32(g, p + "norm_ff1.weight", d);
    b.ff1_gate_w = req_lin(g, p + "ff1.gate_proj.weight", d, d_ff);
    b.ff1_gate_b = req_f32(g, p + "ff1.gate_proj.bias", d_ff);
    b.ff1_up_w = req_lin(g, p + "ff1.up_proj.weight", d, d_ff);
    b.ff1_up_b = req_f32(g, p + "ff1.up_proj.bias", d_ff);
    b.ff1_down_w = req_lin(g, p + "ff1.down_proj.weight", d_ff, d);
    b.ff1_down_b = req_f32(g, p + "ff1.down_proj.bias", d);

    b.norm_attn_w = req_f32(g, p + "norm_attn.weight", d);
    b.attn_q = req_lin(g, p + "attn.linear_q.weight", d, d);
    b.attn_k = req_lin(g, p + "attn.linear_k.weight", d, d);
    b.attn_v = req_lin(g, p + "attn.linear_v.weight", d, d);
    b.attn_out = req_lin(g, p + "attn.linear_out.weight", d, d);
    b.attn_out_b = req_f32(g, p + "attn.linear_out.bias", d);
    b.attn_q_norm = req_f32(g, p + "attn.q_norm.weight", hd);
    b.attn_k_norm = req_f32(g, p + "attn.k_norm.weight", hd);

    b.norm_conv_w = req_f32(g, p + "norm_conv.weight", d);
    b.conv_pw1 = req_lin(g, p + "conv.pointwise1.weight", d, 2 * d);
    b.conv_pw1_b = req_f32(g, p + "conv.pointwise1.bias", 2 * d);
    b.conv_dw_w = req_f32(g, p + "conv.depthwise.weight", d * ck);
    b.conv_dw_w_packed = cpu::ops::pack_dw_conv1d_kc(b.conv_dw_w, hp.enc_d_model, hp.conv_kernel);
    b.conv_dw_b = req_f32(g, p + "conv.depthwise.bias", d);
    b.conv_bn = cpu::ops::fold_batch_norm_1d(req_f32(g, p + "conv.bn.weight", d), req_f32(g, p + "conv.bn.bias", d),
                                             req_f32(g, p + "conv.bn.running_mean", d),
                                             req_f32(g, p + "conv.bn.running_var", d), hp.enc_d_model, hp.conv_bn_eps);
    b.conv_pw2 = req_lin(g, p + "conv.pointwise2.weight", d, d);
    b.conv_pw2_b = req_f32(g, p + "conv.pointwise2.bias", d);

    b.norm_ff2_w = req_f32(g, p + "norm_ff2.weight", d);
    b.ff2_gate_w = req_lin(g, p + "ff2.gate_proj.weight", d, d_ff);
    b.ff2_gate_b = req_f32(g, p + "ff2.gate_proj.bias", d_ff);
    b.ff2_up_w = req_lin(g, p + "ff2.up_proj.weight", d, d_ff);
    b.ff2_up_b = req_f32(g, p + "ff2.up_proj.bias", d_ff);
    b.ff2_down_w = req_lin(g, p + "ff2.down_proj.weight", d_ff, d);
    b.ff2_down_b = req_f32(g, p + "ff2.down_proj.bias", d);
    return b;
}

CohereDecBlockWeights load_dec_block(const Gguf& g, int idx, const CohereHparams& hp) {
    const std::string p = "dec.blocks." + std::to_string(idx) + ".";
    const auto d = static_cast<uint64_t>(hp.dec_d_model);
    const auto kv_d = static_cast<uint64_t>(hp.dec_n_kv_heads) * static_cast<uint64_t>(hp.dec_head_dim);
    const auto cr_d = static_cast<uint64_t>(hp.dec_cross_n_heads) * static_cast<uint64_t>(hp.dec_head_dim);
    const auto hd = static_cast<uint64_t>(hp.dec_head_dim);
    const auto d_ff = static_cast<uint64_t>(hp.dec_d_ff);
    CohereDecBlockWeights b;
    b.norm_self_w = req_f32(g, p + "norm_self.weight", d);
    b.self_q = req_lin(g, p + "self_attn.q.weight", d, d);
    b.self_k = req_lin(g, p + "self_attn.k.weight", d, kv_d);
    b.self_v = req_lin(g, p + "self_attn.v.weight", d, kv_d);
    b.self_out = req_lin(g, p + "self_attn.out.weight", d, d);
    b.self_q_norm = req_f32(g, p + "self_attn.q_norm.weight", hd);
    b.self_k_norm = req_f32(g, p + "self_attn.k_norm.weight", hd);

    b.norm_cross_w = req_f32(g, p + "norm_cross.weight", d);
    b.cross_q = req_lin(g, p + "cross_attn.q.weight", d, cr_d);
    b.cross_k = req_lin(g, p + "cross_attn.k.weight", d, cr_d);
    b.cross_v = req_lin(g, p + "cross_attn.v.weight", d, cr_d);
    b.cross_out = req_lin(g, p + "cross_attn.out.weight", cr_d, d);
    b.cross_q_norm = req_f32(g, p + "cross_attn.q_norm.weight", hd);
    b.cross_k_norm = req_f32(g, p + "cross_attn.k_norm.weight", hd);

    b.norm_ff_w = req_f32(g, p + "norm_ff.weight", d);
    b.ff_gate = req_lin(g, p + "ffn.gate_proj.weight", d, d_ff);
    b.ff_up = req_lin(g, p + "ffn.up_proj.weight", d, d_ff);
    b.ff_down = req_lin(g, p + "ffn.down_proj.weight", d_ff, d);
    return b;
}

void load_timestamp_weights(const Gguf& g, const CohereHparams& hp, CohereWeights& w) {
    const auto ed = static_cast<uint64_t>(hp.enc_d_model);
    if (hp.has_ctc) {
        const auto nc = static_cast<uint64_t>(hp.ts_ctc_n_classes);
        w.ctc_w = req_f32(g, "ts.ctc.weight", ed * nc);
        w.ctc_b = req_f32(g, "ts.ctc.bias", nc);
        w.ctc_token_to_label = get_i32_array_or(g, "stt.cohere_v2.ctc.token_to_label");
    }
    if (hp.has_boundary) {
        const auto h = static_cast<uint64_t>(hp.ts_boundary_hidden);
        const auto sub = static_cast<uint64_t>(hp.ts_subsampling_factor);
        const auto mk = static_cast<uint64_t>(hp.ts_boundary_mel_kernel);
        const auto bk = static_cast<uint64_t>(hp.ts_boundary_kernel);
        w.bnd_enc_proj_w = req_f32(g, "ts.boundary.enc_proj.weight", ed * h);
        w.bnd_enc_proj_b = req_f32(g, "ts.boundary.enc_proj.bias", h);
        w.bnd_subframe_emb = req_f32(g, "ts.boundary.subframe_emb", h * sub);
        w.bnd_mel_proj_w = req_f32(g, "ts.boundary.mel_proj.weight", h * static_cast<uint64_t>(hp.n_mels) * mk);
        w.bnd_mel_proj_w_packed =
            cpu::ops::pack_conv1d_okc(w.bnd_mel_proj_w, hp.ts_boundary_hidden, hp.n_mels, hp.ts_boundary_mel_kernel);
        w.bnd_mel_proj_b = req_f32(g, "ts.boundary.mel_proj.bias", h);
        for (size_t i = 0; i < hp.ts_boundary_dilations.size(); ++i) {
            const std::string p = "ts.boundary.blocks." + std::to_string(i) + ".";
            const float* cw = req_f32(g, p + "conv.weight", h * h * bk);
            w.bnd_blocks.push_back(CohereBoundaryBlockWeights{
                req_f32(g, p + "norm.weight", h), req_f32(g, p + "norm.bias", h), cw,
                cpu::ops::pack_conv1d_okc(cw, hp.ts_boundary_hidden, hp.ts_boundary_hidden, hp.ts_boundary_kernel),
                req_f32(g, p + "conv.bias", h), req_f32(g, p + "pw.weight", h * h), req_f32(g, p + "pw.bias", h)});
        }
        w.bnd_cls_w = req_f32(g, "ts.boundary.classifier.weight", h * 2);
        w.bnd_cls_b = req_f32(g, "ts.boundary.classifier.bias", 2);
    }
}

CohereWeights load_weights(const Gguf& g, const CohereHparams& hp) {
    CohereWeights w;
    const auto c = static_cast<uint64_t>(hp.subsampling_channels);
    const auto ed = static_cast<uint64_t>(hp.enc_d_model);
    const auto dd = static_cast<uint64_t>(hp.dec_d_model);
    const int f3 = cpu::ops::conv_s2_out_dim(cpu::ops::conv_s2_out_dim(cpu::ops::conv_s2_out_dim(hp.n_mels)));
    const auto flat_d = c * static_cast<uint64_t>(f3);
    w.sub_conv0_w = req_f32(g, "enc.pre_encode.conv.0.weight", 9 * c);
    w.sub_conv0_w_packed = cpu::ops::pack_conv2d_c1_3x3(w.sub_conv0_w, hp.subsampling_channels);
    w.sub_conv0_b = req_f32(g, "enc.pre_encode.conv.0.bias", c);
    w.sub_conv2_w = req_f32(g, "enc.pre_encode.conv.2.weight", 9 * c);
    w.sub_conv2_w_packed = cpu::ops::pack_dw_conv2d_3x3(w.sub_conv2_w, hp.subsampling_channels);
    w.sub_conv2_b = req_f32(g, "enc.pre_encode.conv.2.bias", c);
    w.sub_conv3_w = req_f32(g, "enc.pre_encode.conv.3.weight", c * c);
    w.sub_conv3_b = req_f32(g, "enc.pre_encode.conv.3.bias", c);
    w.sub_conv5_w = req_f32(g, "enc.pre_encode.conv.5.weight", 9 * c);
    w.sub_conv5_w_packed = cpu::ops::pack_dw_conv2d_3x3(w.sub_conv5_w, hp.subsampling_channels);
    w.sub_conv5_b = req_f32(g, "enc.pre_encode.conv.5.bias", c);
    w.sub_conv6_w = req_f32(g, "enc.pre_encode.conv.6.weight", c * c);
    w.sub_conv6_b = req_f32(g, "enc.pre_encode.conv.6.bias", c);
    w.sub_out_w = req_lin(g, "enc.pre_encode.out.weight", flat_d, ed);
    w.sub_out_b = req_f32(g, "enc.pre_encode.out.bias", ed);

    for (int i = 0; i < hp.enc_n_layers; ++i) w.enc_blocks.push_back(load_enc_block(g, i, hp));
    w.enc_final_norm_w = req_f32(g, "enc.final_norm.weight", ed);
    w.enc_dec_proj_w = req_lin(g, "enc_dec_proj.weight", ed, dd);

    w.dec_embed_w = req_lin(g, "dec.embed.token.weight", dd, static_cast<uint64_t>(hp.vocab_size));
    for (int i = 0; i < hp.dec_n_layers; ++i) w.dec_blocks.push_back(load_dec_block(g, i, hp));
    w.dec_final_norm_w = req_f32(g, "dec.final_norm.weight", dd);

    load_timestamp_weights(g, hp, w);

    if (const TensorInfo* win = g.find("frontend.window"); win && win->type == 0) {
        const auto* p = req_f32(g, "frontend.window", static_cast<uint64_t>(hp.win_length));
        w.frontend_window.assign(p, p + win->elements());
    }
    if (const TensorInfo* fb = g.find("frontend.mel_filterbank"); fb && fb->type == 0) {
        const auto fb_n = static_cast<uint64_t>(hp.n_mels) * static_cast<uint64_t>(hp.n_fft / 2 + 1);
        const auto* p = req_f32(g, "frontend.mel_filterbank", fb_n);
        w.frontend_mel_fb.assign(p, p + fb->elements());
    }

    w.vocab = get_str_array_or(g, "tokenizer.ggml.tokens");
    if (w.vocab.empty()) throw std::runtime_error("cohere_v2: missing tokenizer.ggml.tokens");
    return w;
}

dsp::MelConfig make_mel_config(const CohereHparams& hp, const CohereWeights& w) {
    dsp::MelConfig cfg;
    cfg.sample_rate = hp.sample_rate;
    cfg.n_fft = hp.n_fft;
    cfg.win_length = hp.win_length;
    cfg.hop_length = hp.hop_length;
    cfg.n_mels = hp.n_mels;
    cfg.f_min = hp.f_min;
    cfg.f_max = hp.f_max;
    cfg.pre_emphasis = hp.pre_emphasis;
    cfg.log_zero_guard = hp.log_zero_guard;
    cfg.norm_eps = hp.normalize_eps;
    cfg.drop_last_frame = false;
    cfg.pad_mode = dsp::PadMode::Constant;
    cfg.window_kind = dsp::WindowKind::HannSymmetric;
    cfg.normalize = dsp::NormalizeMode::PerFeature;
    cfg.custom_window = w.frontend_window;
    cfg.custom_mel_fb = w.frontend_mel_fb;
    return cfg;
}

struct TranscribeCtx {
    const CohereHparams* hp = nullptr;
    const CohereWeights* w = nullptr;
    const dsp::MelConfig* mel_cfg = nullptr;
    const AudioRunOptions* opts = nullptr;
    bool need_ts = false;
    int n_threads = 1;
};

int64_t sample_to_ms(size_t sample, int sample_rate) {
    return static_cast<int64_t>(std::llround(static_cast<double>(sample) * 1000.0 / sample_rate));
}

bool transcribe_one_chunk(const TranscribeCtx& ctx, const float* pcm16k, const ChunkSpan& span,
                          std::string& detected_lang, ChunkResult& out) {
    if (span.end <= span.start) return false;
    const dsp::MelSpectrogram mel =
        dsp::compute_mel_spectrogram(pcm16k + span.start, span.end - span.start, *ctx.mel_cfg);
    if (mel.n_frames <= 0) return false;

    const EncoderOutput enc = run_encoder_cpu(*ctx.hp, *ctx.w, mel, ctx.need_ts, ctx.n_threads);
    if (enc.t_enc <= 0) return false;

    const DecodeResult dec =
        run_decoder_cpu(*ctx.hp, *ctx.w, enc.enc_proj.data(), enc.t_enc, ctx.opts->language, ctx.n_threads);
    if (detected_lang.empty() && !dec.detected_language.empty()) detected_lang = dec.detected_language;
    if (dec.token_ids.empty()) return false;

    out.start_ms = sample_to_ms(span.start, ctx.hp->sample_rate);
    out.end_ms = sample_to_ms(span.end, ctx.hp->sample_rate);
    out.cut_ms = (span.cut_sample > 0) ? sample_to_ms(span.cut_sample, ctx.hp->sample_rate) : 0;
    out.text = detokenize_cohere_tokens(*ctx.hp, *ctx.w, dec.token_ids, detected_lang);
    if (ctx.need_ts) {
        out.words = align_word_timestamps(
            *ctx.hp, *ctx.w, TimestampInput{&dec.token_ids, &enc, &mel, &detected_lang, out.start_ms, ctx.n_threads});
    }
    return !out.text.empty() || !out.words.empty();
}

}  // namespace

CohereV2Model::CohereV2Model(std::unique_ptr<Gguf> gguf)
    : gguf_(std::move(gguf)), hp_(parse_hparams(*gguf_)), w_(load_weights(*gguf_, hp_)) {}

AudioTranscript CohereV2Model::transcribe(const float* pcm16k, size_t n_samples, const AudioRunOptions& opts) {
    AudioTranscript res;
    res.duration_s = static_cast<double>(n_samples) / static_cast<double>(hp_.sample_rate);
    if (!pcm16k || n_samples == 0) return res;

    const int n_threads = resolve_audio_threads(opts.n_threads);
    const dsp::MelConfig mel_cfg = make_mel_config(hp_, w_);
    const ChunkerConfig chunk_cfg{hp_.sample_rate, hp_.max_audio_clip_s, hp_.overlap_s, hp_.energy_window_samples};
    const std::vector<ChunkSpan> spans = plan_energy_chunks(pcm16k, n_samples, chunk_cfg);
    const TranscribeCtx ctx{&hp_, &w_, &mel_cfg, &opts, opts.word_timestamps || spans.size() > 1, n_threads};

    std::vector<ChunkResult> chunk_results;
    chunk_results.reserve(spans.size());
    std::string detected_lang;
    for (const ChunkSpan& span : spans) {
        ChunkResult cr;
        if (transcribe_one_chunk(ctx, pcm16k, span, detected_lang, cr)) chunk_results.push_back(std::move(cr));
    }

    res.language = detected_lang;
    const bool no_space = !detected_lang.empty() && hp_.no_space_languages.contains(detected_lang);
    stitch_chunk_results(chunk_results, no_space, res.text, res.words);

    if (!res.text.empty()) {
        AudioSegment seg;
        seg.text = res.text;
        seg.start_ms = 0;
        seg.end_ms = static_cast<int64_t>(std::llround(res.duration_s * 1000.0));
        if (opts.word_timestamps) seg.words = res.words;
        res.segments.push_back(std::move(seg));
    }
    if (!opts.word_timestamps) res.words.clear();
    return res;
}

std::unique_ptr<AudioModel> load_cohere_v2_cpu(std::unique_ptr<Gguf> gguf) {
    return std::make_unique<CohereV2Model>(std::move(gguf));
}

}  // namespace tona::models::audio::cohere_v2
