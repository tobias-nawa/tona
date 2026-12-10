// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared synthetic minimal Nemotron-3-Diarization GGUF fixture builder for audio unit tests.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "models/audio/dsp/fft.h"
#include "models/audio/dsp/mel.h"
#include "models/audio/tests/mini_parakeet_fixture.h"

namespace tona::models::audio::test {

inline void add_mini_diar_hparams(MiniGgufBuilder& b) {
    b.kv_str("general.architecture", "nemotron3_diar");
    b.kv_i32("stt.frontend.sample_rate", 16000);
    b.kv_i32("stt.frontend.num_mels", 16);
    b.kv_i32("stt.frontend.n_fft", 64);
    b.kv_i32("stt.frontend.hop_length", 160);
    b.kv_i32("stt.frontend.win_length", 48);
    b.kv_str("stt.frontend.window", "hann_symmetric");
    b.kv_str("stt.frontend.normalize", "none");
    b.kv_f32("stt.frontend.pre_emphasis", 0.97f);

    b.kv_i32("stt.nemotron3_diar.max_speakers", 4);
    b.kv_i32("stt.nemotron3_diar.frame_hop", 640);
    b.kv_i32("stt.nemotron3_diar.output_hop", 160);
    b.kv_i32("stt.nemotron3_diar.upsample_factor", 4);
    b.kv_i32("stt.nemotron3_diar.encoder.n_layers", 2);
    b.kv_i32("stt.nemotron3_diar.encoder.d_model", 32);
    b.kv_i32("stt.nemotron3_diar.encoder.n_heads", 2);
    b.kv_i32("stt.nemotron3_diar.encoder.d_ff", 64);
    b.kv_i32("stt.nemotron3_diar.encoder.feat_in", 16);
    b.kv_i32("stt.nemotron3_diar.encoder.subsampling_factor", 4);
    b.kv_f32("stt.nemotron3_diar.encoder.rope_base", 10000.0f);
    b.kv_f32("stt.nemotron3_diar.encoder.rotary_fraction", 1.0f);
    b.kv_f32("stt.nemotron3_diar.encoder.layer_norm_eps", 1e-5f);
    b.kv_i32("stt.nemotron3_diar.head.d_model", 32);

    b.kv_i32("stt.nemotron3_diar.aosc.spkcache_sil_frames_per_spk", 1);
    b.kv_f32("stt.nemotron3_diar.aosc.pred_score_threshold", 0.25f);
    b.kv_f32("stt.nemotron3_diar.aosc.scores_boost_latest", 0.05f);
    b.kv_f32("stt.nemotron3_diar.aosc.sil_threshold", 0.20f);
    b.kv_f32("stt.nemotron3_diar.aosc.strong_boost_rate", 0.75f);
    b.kv_f32("stt.nemotron3_diar.aosc.weak_boost_rate", 1.5f);
    b.kv_f32("stt.nemotron3_diar.aosc.min_pos_scores_rate", 0.5f);
    b.kv_i32("stt.nemotron3_diar.aosc.max_index", 99999);

    b.kv_i32("stt.nemotron3_diar.stream.spkcache_len", 16);
    b.kv_i32("stt.nemotron3_diar.stream.fifo_len", 4);
    b.kv_i32("stt.nemotron3_diar.stream.chunk_len", 12);
    b.kv_i32("stt.nemotron3_diar.stream.chunk_right_context", 2);
    b.kv_i32("stt.nemotron3_diar.stream.spkcache_update_period", 10);
}

inline void write_mini_nemotron_diar_gguf(const std::string& path, float spk0_bias = 0.9f) {
    MiniGgufBuilder b;
    add_mini_diar_hparams(b);

    const std::vector<float> win = dsp::make_hann_window(48, false);
    const std::vector<float> fb = dsp::make_slaney_mel_filterbank(16000, 64, 16, 0.0f, 8000.0f);
    b.tensor_f32("frontend.window", {48}, win);
    b.tensor_f32("frontend.mel_filterbank", {33, 16}, fb);

    const std::vector<float> ones32(32, 1.0f);
    const std::vector<float> zeros32(32, 0.0f);
    const std::vector<float> zeros64(64, 0.0f);
    b.tensor_q8("enc.pre_encode.proj.weight", 64, 32, 0.25f);
    b.tensor_f32("enc.embed.norm.weight", {32}, ones32);
    b.tensor_f32("enc.embed.norm.bias", {32}, zeros32);

    for (int l = 0; l < 2; ++l) {
        const std::string p = "enc.blocks." + std::to_string(l) + ".";
        b.tensor_f32(p + "norm_1.weight", {32}, ones32);
        b.tensor_f32(p + "norm_1.bias", {32}, zeros32);
        b.tensor_q8(p + "attn.qkv.weight", 32, 96, 0.2f);
        b.tensor_q8(p + "attn.out.weight", 32, 32, 0.2f);
        b.tensor_f32(p + "attn.out.bias", {32}, zeros32);
        b.tensor_f32(p + "norm_2.weight", {32}, ones32);
        b.tensor_f32(p + "norm_2.bias", {32}, zeros32);
        b.tensor_q8(p + "ff.in.weight", 32, 64, 0.2f);
        b.tensor_f32(p + "ff.in.bias", {64}, zeros64);
        b.tensor_q8(p + "ff.out.weight", 64, 32, 0.2f);
        b.tensor_f32(p + "ff.out.bias", {32}, zeros32);
    }
    b.tensor_f32("enc.final_norm.weight", {32}, ones32);
    b.tensor_f32("enc.final_norm.bias", {32}, zeros32);

    b.tensor_q8("diar.encoder_proj.weight", 32, 32, 0.25f);
    b.tensor_f32("diar.encoder_proj.bias", {32}, zeros32);

    // Near-identity center tap on subpixel upsampler conv [3, 32, 128].
    std::vector<float> up_w(size_t{128} * 32 * 3, 0.0f);
    for (int sf = 0; sf < 4; ++sf) {
        for (int c = 0; c < 32; ++c) {
            const int oc = sf * 32 + c;
            up_w[(static_cast<size_t>(oc) * 32 + c) * 3 + 1] = 0.8f;
        }
    }
    b.tensor_f32("diar.upsample.conv.weight", {3, 32, 128}, up_w);
    b.tensor_f32("diar.upsample.conv.bias", {128}, std::vector<float>(128, 0.1f));

    b.tensor_q8("diar.fc1.weight", 32, 32, 0.25f);
    b.tensor_f32("diar.fc1.bias", {32}, std::vector<float>(32, 0.1f));
    b.tensor_q8("diar.single_spk_head.weight", 32, 4, 0.25f);
    b.tensor_f32("diar.single_spk_head.bias", {4}, {spk0_bias, -1.5f, -2.0f, -2.5f});
    b.tensor_f32("diar.sil_emb", {32}, std::vector<float>(32, 0.01f));
    b.write(path);
}

}  // namespace tona::models::audio::test
