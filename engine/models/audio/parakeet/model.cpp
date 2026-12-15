// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/parakeet/model.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "models/audio/dsp/mel.h"
#include "models/audio/dsp/sp_decode.h"
#include "models/audio/gguf_validate.h"
#include "models/audio/parakeet/encoder_cpu.h"
#include "models/audio/parakeet/tdt_decode.h"
#include "models/audio/parakeet/vad.h"

namespace tona::models::audio::parakeet {

namespace {

constexpr const char* kTag = "parakeet";

int get_int_or(const Gguf& g, const std::string& key, int fallback) {
    return get_checked_int_or(g, kTag, key, fallback);
}

float get_float_or(const Gguf& g, const std::string& key, float fallback) {
    auto it = g.kv().find(key);
    if (it == g.kv().end()) return fallback;
    if (const auto* d = std::get_if<double>(&it->second.v)) return static_cast<float>(*d);
    if (const auto* u = std::get_if<uint64_t>(&it->second.v)) return static_cast<float>(*u);
    if (const auto* i = std::get_if<int64_t>(&it->second.v)) return static_cast<float>(*i);
    return fallback;
}

bool get_bool_or(const Gguf& g, const std::string& key, bool fallback) {
    auto it = g.kv().find(key);
    if (it == g.kv().end()) return fallback;
    if (const auto* b = std::get_if<bool>(&it->second.v)) return *b;
    return fallback;
}

std::string get_str_or(const Gguf& g, const std::string& key, const std::string& fallback) {
    auto it = g.kv().find(key);
    if (it == g.kv().end()) return fallback;
    if (const auto* s = std::get_if<std::string>(&it->second.v)) return *s;
    return fallback;
}

std::vector<std::string> load_vocab(const Gguf& g) {
    auto it = g.kv().find("tokenizer.ggml.tokens");
    if (it == g.kv().end()) throw std::runtime_error("parakeet: missing tokenizer.ggml.tokens");
    const auto* arr = std::get_if<GgufArray>(&it->second.v);
    if (!arr) throw std::runtime_error("parakeet: tokenizer.ggml.tokens is not an array");
    std::vector<std::string> vocab;
    vocab.reserve(arr->size());
    for (const auto& item : *arr) {
        const auto* s = std::get_if<std::string>(&item.v);
        if (!s) throw std::runtime_error("parakeet: non-string entry in tokenizer.ggml.tokens");
        vocab.push_back(*s);
    }
    return vocab;
}

const float* req_f32(const Gguf& g, const std::string& name, uint64_t expected) {
    return req_f32_elems(g, kTag, name, expected);
}

const TensorInfo* req_lin(const Gguf& g, const std::string& name, uint64_t in_d, uint64_t out_d) {
    return req_linear_2d(g, kTag, name, in_d, out_d);
}

const TensorInfo* req_pw(const Gguf& g, const std::string& name, uint64_t in_d, uint64_t out_d) {
    return req_pointwise_linear(g, kTag, name, in_d, out_d);
}

bool all_positive(std::initializer_list<int> vals) {
    return std::all_of(vals.begin(), vals.end(), [](int v) { return v > 0; });
}

bool valid_segment_duration_s(float seconds, int sample_rate, bool require_positive) {
    if (!std::isfinite(seconds)) return false;
    // Cap at INT_MAX samples (~37.3 h at 16 kHz) so size_t sample counts and int frame counts cannot overflow.
    constexpr double kMaxSegmentSamples = static_cast<double>(std::numeric_limits<int>::max());
    const double samples = static_cast<double>(seconds) * static_cast<double>(sample_rate);
    const double min_samples = require_positive ? 1.0 : 0.0;
    return (require_positive ? (seconds > 0.0f) : (seconds >= 0.0f)) && samples >= min_samples &&
           samples <= kMaxSegmentSamples;
}

bool valid_segmenter_hparams(const ParakeetHparams& hp) {
    if (!valid_segment_duration_s(hp.max_segment_s, hp.sample_rate, true) ||
        !valid_segment_duration_s(hp.scan_block_s, hp.sample_rate, true) ||
        !valid_segment_duration_s(hp.min_segment_s, hp.sample_rate, false) ||
        !valid_segment_duration_s(hp.min_pause_s, hp.sample_rate, false)) {
        return false;
    }
    return !hp.has_vad || (all_positive({hp.vad_hidden, hp.vad_ctx_kernel}) && (hp.vad_ctx_kernel & 1) == 1);
}

void validate_hparams(const ParakeetHparams& hp, size_t n_tensors) {
    if (!all_positive({hp.sample_rate, hp.hop_length, hp.n_fft, hp.win_length, hp.n_mels})) {
        throw std::runtime_error("parakeet: invalid frontend audio hyperparameters");
    }
    if (hp.subsampling_factor != 8) {
        throw std::runtime_error("parakeet: only 8x Conv2D subsampling is supported");
    }
    if (checked_audio_frame_ms(hp.hop_length, hp.subsampling_factor, hp.sample_rate) <= 0) {
        throw std::runtime_error("parakeet: derived frame_ms must be positive and within range");
    }
    if (!all_positive({hp.d_model, hp.n_heads, hp.n_layers, hp.d_ff, hp.conv_kernel, hp.subsampling_channels}) ||
        hp.d_model % hp.n_heads != 0 || (hp.conv_kernel & 1) != 1) {
        throw std::runtime_error("parakeet: invalid encoder dimensions");
    }
    if (!all_positive({hp.pred_hidden, hp.pred_layers, hp.pred_vocab, hp.joint_hidden, hp.max_symbols}) ||
        hp.blank_id < 0 || hp.blank_id >= hp.pred_vocab) {
        throw std::runtime_error("parakeet: invalid predictor / joint hyperparameters");
    }
    if (hp.num_extra_outputs < 0 || hp.durations.size() > static_cast<size_t>(hp.num_extra_outputs)) {
        throw std::runtime_error("parakeet: tdt.durations count exceeds joint.num_extra_outputs");
    }
    if (!valid_segmenter_hparams(hp)) {
        throw std::runtime_error("parakeet: invalid VAD / segmenter hyperparameters");
    }
    if (static_cast<size_t>(hp.n_layers) > n_tensors || static_cast<size_t>(hp.pred_layers) > n_tensors) {
        throw std::runtime_error("parakeet: layer count exceeds tensor count");
    }
}

ParakeetHparams parse_hparams(const Gguf& g) {
    if (g.get_string("general.architecture") != "parakeet") {
        throw std::runtime_error("parakeet: unexpected general.architecture");
    }
    ParakeetHparams hp;
    hp.sample_rate = get_int_or(g, "stt.frontend.sample_rate", 16000);
    hp.n_fft = get_int_or(g, "stt.frontend.n_fft", 512);
    hp.win_length = get_int_or(g, "stt.frontend.win_length", 400);
    hp.hop_length = get_int_or(g, "stt.frontend.hop_length", 160);
    hp.n_mels = get_int_or(g, "stt.frontend.num_mels", 128);
    hp.pre_emphasis = get_float_or(g, "stt.frontend.pre_emphasis", 0.97f);
    hp.f_min = get_float_or(g, "stt.frontend.f_min", 0.0f);
    hp.f_max = get_float_or(g, "stt.frontend.f_max", 8000.0f);

    hp.n_layers = get_int_or(g, "stt.parakeet.encoder.n_layers", 24);
    hp.d_model = get_int_or(g, "stt.parakeet.encoder.d_model", 1024);
    hp.n_heads = get_int_or(g, "stt.parakeet.encoder.n_heads", 8);
    hp.d_ff = get_int_or(g, "stt.parakeet.encoder.d_ff", 4096);
    hp.conv_kernel = get_int_or(g, "stt.parakeet.encoder.conv_kernel", 9);
    hp.subsampling_factor = get_int_or(g, "stt.parakeet.encoder.subsampling_factor", 8);
    hp.subsampling_channels = get_int_or(g, "stt.parakeet.encoder.subsampling_channels", 256);
    hp.xscaling = get_bool_or(g, "stt.parakeet.encoder.xscaling", false);

    hp.pred_hidden = get_int_or(g, "stt.parakeet.predictor.hidden", 640);
    hp.pred_layers = get_int_or(g, "stt.parakeet.predictor.n_layers", 2);
    hp.pred_vocab = get_int_or(g, "stt.parakeet.predictor.vocab", 8193);
    hp.blank_id = get_int_or(g, "tokenizer.ggml.blank_token_id", hp.pred_vocab - 1);
    hp.unk_id = get_int_or(g, "tokenizer.ggml.unknown_token_id", 0);
    hp.joint_hidden = get_int_or(g, "stt.parakeet.joint.hidden", 640);
    hp.num_extra_outputs = get_int_or(g, "stt.parakeet.joint.num_extra_outputs", 5);
    hp.max_symbols = get_int_or(g, "stt.parakeet.tdt.max_symbols", 10);
    hp.global_symbol_budget = (get_str_or(g, "stt.parakeet.tdt.symbol_budget", "global") == "global");
    if (g.has("stt.parakeet.tdt.durations")) {
        // NeMo TDT duration bins are small frame skips (typically 0..4); cap at 1024 frames (~82 s at 80 ms/frame).
        constexpr int64_t kMaxTdtDuration = 1024;
        const auto raw = g.get_int_array("stt.parakeet.tdt.durations");
        hp.durations.clear();
        hp.durations.reserve(raw.size());
        for (int64_t v : raw) {
            if (v < 0 || v > kMaxTdtDuration) {
                throw std::runtime_error("parakeet: stt.parakeet.tdt.durations entry out of range");
            }
            hp.durations.push_back(static_cast<int>(v));
        }
    }

    hp.has_vad = (g.find("vad.proj.weight") != nullptr);
    hp.vad_hidden = get_int_or(g, "stt.parakeet.vad.hidden", 128);
    hp.vad_ctx_kernel = get_int_or(g, "stt.parakeet.vad.context_kernel", 5);
    hp.vad_threshold = get_float_or(g, "stt.parakeet.vad.speech_threshold", 0.5f);
    hp.vad_min_speech_s = get_float_or(g, "stt.parakeet.vad.min_speech_seconds", 0.1f);
    hp.vad_min_gap_s = get_float_or(g, "stt.parakeet.vad.min_gap_seconds", 0.1f);
    hp.max_segment_s = get_float_or(g, "stt.parakeet.segmenter.max_segment_seconds", 30.0f);
    hp.min_segment_s = get_float_or(g, "stt.parakeet.segmenter.min_segment_seconds", 1.0f);
    hp.min_pause_s = get_float_or(g, "stt.parakeet.segmenter.min_pause_seconds", 0.2f);
    hp.scan_block_s = get_float_or(g, "stt.parakeet.segmenter.scan_block_seconds", 120.0f);

    validate_hparams(hp, g.tensors().size());
    return hp;
}

ParakeetBlockWeights load_block(const Gguf& g, int idx, const ParakeetHparams& hp) {
    const std::string p = "enc.blocks." + std::to_string(idx) + ".";
    const auto d = static_cast<uint64_t>(hp.d_model);
    const auto d_ff = static_cast<uint64_t>(hp.d_ff);
    const auto ck = static_cast<uint64_t>(hp.conv_kernel);
    ParakeetBlockWeights b;
    b.norm_ff1_w = req_f32(g, p + "norm_ff1.weight", d);
    b.norm_ff1_b = req_f32(g, p + "norm_ff1.bias", d);
    b.ff1_l1 = req_lin(g, p + "ff1.linear1.weight", d, d_ff);
    b.ff1_l2 = req_lin(g, p + "ff1.linear2.weight", d_ff, d);

    b.norm_attn_w = req_f32(g, p + "norm_attn.weight", d);
    b.norm_attn_b = req_f32(g, p + "norm_attn.bias", d);
    b.attn_q = req_lin(g, p + "attn.linear_q.weight", d, d);
    b.attn_k = req_lin(g, p + "attn.linear_k.weight", d, d);
    b.attn_v = req_lin(g, p + "attn.linear_v.weight", d, d);
    b.attn_out = req_lin(g, p + "attn.linear_out.weight", d, d);
    b.attn_pos = req_lin(g, p + "attn.linear_pos.weight", d, d);
    b.pos_bias_u = req_f32(g, p + "attn.pos_bias_u", d);
    b.pos_bias_v = req_f32(g, p + "attn.pos_bias_v", d);

    b.norm_conv_w = req_f32(g, p + "norm_conv.weight", d);
    b.norm_conv_b = req_f32(g, p + "norm_conv.bias", d);
    b.conv_pw1 = req_pw(g, p + "conv.pointwise1.weight", d, 2 * d);
    b.conv_dw_w = req_f32(g, p + "conv.depthwise.weight", d * ck);
    b.conv_dw_w_packed = ops::pack_dw_conv1d_kc(b.conv_dw_w, hp.d_model, hp.conv_kernel);
    b.conv_pw2 = req_pw(g, p + "conv.pointwise2.weight", d, d);
    b.conv_bn = ops::fold_batch_norm_1d(req_f32(g, p + "conv.bn.weight", d), req_f32(g, p + "conv.bn.bias", d),
                                        req_f32(g, p + "conv.bn.running_mean", d),
                                        req_f32(g, p + "conv.bn.running_var", d), hp.d_model);

    b.norm_ff2_w = req_f32(g, p + "norm_ff2.weight", d);
    b.norm_ff2_b = req_f32(g, p + "norm_ff2.bias", d);
    b.ff2_l1 = req_lin(g, p + "ff2.linear1.weight", d, d_ff);
    b.ff2_l2 = req_lin(g, p + "ff2.linear2.weight", d_ff, d);

    b.norm_out_w = req_f32(g, p + "norm_out.weight", d);
    b.norm_out_b = req_f32(g, p + "norm_out.bias", d);
    return b;
}

ParakeetWeights load_weights(const Gguf& g, const ParakeetHparams& hp) {
    ParakeetWeights w;
    const auto c = static_cast<uint64_t>(hp.subsampling_channels);
    const auto d = static_cast<uint64_t>(hp.d_model);
    const auto ph = static_cast<uint64_t>(hp.pred_hidden);
    const auto pv = static_cast<uint64_t>(hp.pred_vocab);
    const auto jh = static_cast<uint64_t>(hp.joint_hidden);
    const auto jo = pv + static_cast<uint64_t>(hp.num_extra_outputs);
    const int f3 = ops::conv_s2_out_dim(ops::conv_s2_out_dim(ops::conv_s2_out_dim(hp.n_mels)));
    const auto flat_d = c * static_cast<uint64_t>(f3);
    w.sub_conv0_w = req_f32(g, "enc.pre_encode.conv.0.weight", 9 * c);
    w.sub_conv0_w_packed = ops::pack_conv2d_c1_3x3(w.sub_conv0_w, hp.subsampling_channels);
    w.sub_conv0_b = req_f32(g, "enc.pre_encode.conv.0.bias", c);
    w.sub_conv2_w = req_f32(g, "enc.pre_encode.conv.2.weight", 9 * c);
    w.sub_conv2_w_packed = ops::pack_dw_conv2d_3x3(w.sub_conv2_w, hp.subsampling_channels);
    w.sub_conv2_b = req_f32(g, "enc.pre_encode.conv.2.bias", c);
    w.sub_conv3_w = req_f32(g, "enc.pre_encode.conv.3.weight", c * c);
    w.sub_conv3_b = req_f32(g, "enc.pre_encode.conv.3.bias", c);
    w.sub_conv5_w = req_f32(g, "enc.pre_encode.conv.5.weight", 9 * c);
    w.sub_conv5_w_packed = ops::pack_dw_conv2d_3x3(w.sub_conv5_w, hp.subsampling_channels);
    w.sub_conv5_b = req_f32(g, "enc.pre_encode.conv.5.bias", c);
    w.sub_conv6_w = req_f32(g, "enc.pre_encode.conv.6.weight", c * c);
    w.sub_conv6_b = req_f32(g, "enc.pre_encode.conv.6.bias", c);
    w.sub_out_w = req_lin(g, "enc.pre_encode.out.weight", flat_d, d);
    w.sub_out_b = req_f32(g, "enc.pre_encode.out.bias", d);

    for (int i = 0; i < hp.n_layers; ++i) w.blocks.push_back(load_block(g, i, hp));

    w.pred_embed = req_lin(g, "pred.embed.weight", ph, pv);
    for (int l = 0; l < hp.pred_layers; ++l) {
        const std::string p = "pred.lstm." + std::to_string(l) + ".";
        const TensorInfo* wx = req_lin(g, p + "Wx", ph, 4 * ph);
        const TensorInfo* wh = req_lin(g, p + "Wh", ph, 4 * ph);
        const float* bias = req_f32(g, p + "bias", 4 * ph);
        w.lstm.push_back({wx, wh, bias});
    }

    w.joint_enc_w = req_lin(g, "joint.enc.weight", d, jh);
    w.joint_enc_b = req_f32(g, "joint.enc.bias", jh);
    w.joint_pred_w = req_lin(g, "joint.pred.weight", ph, jh);
    w.joint_pred_b = req_f32(g, "joint.pred.bias", jh);
    w.joint_out_w = req_lin(g, "joint.out.weight", jh, jo);
    w.joint_out_b = req_f32(g, "joint.out.bias", jo);

    if (hp.has_vad) {
        const auto vh = static_cast<uint64_t>(hp.vad_hidden);
        const auto vk = static_cast<uint64_t>(hp.vad_ctx_kernel);
        w.vad_proj_w = req_f32(g, "vad.proj.weight", d * vh);
        w.vad_proj_b = req_f32(g, "vad.proj.bias", vh);
        w.vad_ctx_w = req_f32(g, "vad.ctx.weight", vh * vh * vk);
        w.vad_ctx_w_packed = ops::pack_conv1d_okc(w.vad_ctx_w, hp.vad_hidden, hp.vad_hidden, hp.vad_ctx_kernel);
        w.vad_ctx_b = req_f32(g, "vad.ctx.bias", vh);
        w.vad_out_w = req_f32(g, "vad.out.weight", vh);
        w.vad_out_b = req_f32(g, "vad.out.bias", 1);
    }
    w.vocab = load_vocab(g);
    return w;
}

dsp::MelConfig make_mel_config(const ParakeetHparams& hp) {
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

}  // namespace

ParakeetModel::ParakeetModel(std::unique_ptr<Gguf> gguf)
    : gguf_(std::move(gguf)), hp_(parse_hparams(*gguf_)), w_(load_weights(*gguf_, hp_)) {}

AudioTranscript ParakeetModel::transcribe(const float* pcm16k, size_t n_samples, const AudioRunOptions& opts) {
    AudioTranscript res;
    res.duration_s = static_cast<double>(n_samples) / static_cast<double>(hp_.sample_rate);
    if (!pcm16k || n_samples == 0) return res;

    const int n_threads = resolve_audio_threads(opts.n_threads);
    const dsp::MelConfig mel_cfg = make_mel_config(hp_);
    const int frame_ms = checked_audio_frame_ms(hp_.hop_length, hp_.subsampling_factor, hp_.sample_rate);

    std::vector<SampleSpan> spans;
    if (res.duration_s > static_cast<double>(hp_.max_segment_s)) {
        spans = segment_long_audio(hp_, w_, pcm16k, n_samples, n_threads);
    } else {
        spans.push_back(SampleSpan{0, n_samples});
    }

    for (const SampleSpan& span : spans) {
        if (span.end <= span.start) continue;
        const size_t chunk_len = span.end - span.start;
        const dsp::MelSpectrogram mel = dsp::compute_mel_spectrogram(pcm16k + span.start, chunk_len, mel_cfg);
        if (mel.n_frames <= 0) continue;

        int t_enc = 0;
        const std::vector<float> enc_out = run_encoder_cpu(hp_, w_, mel, t_enc, n_threads);
        if (t_enc <= 0) continue;

        const std::vector<dsp::TimedToken> tokens = run_tdt_decode(hp_, w_, enc_out.data(), t_enc, n_threads);
        if (tokens.empty()) continue;

        const int64_t offset_ms =
            static_cast<int64_t>(std::llround(static_cast<double>(span.start) * 1000.0 / hp_.sample_rate));
        dsp::SpDecodeConfig dec_cfg{frame_ms, offset_ms, hp_.blank_id, hp_.unk_id};
        AudioSegment seg;
        seg.text = dsp::decode_sp_tokens(w_.vocab, tokens, dec_cfg, seg.words);
        if (seg.text.empty()) continue;
        seg.start_ms = seg.words.empty() ? offset_ms : seg.words.front().start_ms;
        seg.end_ms = seg.words.empty() ? offset_ms : seg.words.back().end_ms;
        for (const auto& wd : seg.words) res.words.push_back(wd);
        if (!res.text.empty()) res.text.push_back(' ');
        res.text.append(seg.text);
        res.segments.push_back(std::move(seg));
    }
    return res;
}

std::unique_ptr<AudioModel> load_parakeet_cpu(std::unique_ptr<Gguf> gguf) {
    return std::make_unique<ParakeetModel>(std::move(gguf));
}

}  // namespace tona::models::audio::parakeet
