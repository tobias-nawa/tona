// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Regression tests verifying audio GGUF loaders reject undersized or malformed tensor shapes cleanly.
#include <cstdio>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gguf/gguf.h"
#include "models/audio/cohere_v2/decoder_cpu.h"
#include "models/audio/registry.h"
#include "models/audio/tests/mini_nemotron_diar_fixture.h"
#include "models/audio/tests/mini_parakeet_fixture.h"

namespace {

using namespace tona;
using namespace tona::models::audio;
using namespace tona::models::audio::test;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

bool load_throws_with(const MiniGgufBuilder& b, const char* filename, const char* needle) {
    const std::string path = (std::filesystem::temp_directory_path() / filename).string();
    b.write(path);
    bool matched = false;
    try {
        (void)load_cpu_model(path);
    } catch (const std::runtime_error& e) {
        matched = !needle || std::string_view(e.what()).contains(needle);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return matched;
}

bool load_throws(const MiniGgufBuilder& b, const char* filename) { return load_throws_with(b, filename, nullptr); }

void add_base_cohere_hparams(MiniGgufBuilder& b) {
    b.kv_str("general.architecture", "cohere_v2");
    b.kv_i32("stt.frontend.sample_rate", 16000);
    b.kv_i32("stt.frontend.n_fft", 512);
    b.kv_i32("stt.frontend.win_length", 400);
    b.kv_i32("stt.frontend.hop_length", 160);
    b.kv_i32("stt.frontend.num_mels", 32);
    b.kv_i32("stt.cohere_v2.encoder.n_layers", 1);
    b.kv_i32("stt.cohere_v2.encoder.d_model", 32);
    b.kv_i32("stt.cohere_v2.encoder.n_heads", 2);
    b.kv_i32("stt.cohere_v2.encoder.head_dim", 16);
    b.kv_i32("stt.cohere_v2.encoder.d_ff", 64);
    b.kv_i32("stt.cohere_v2.encoder.conv_kernel", 5);
    b.kv_i32("stt.cohere_v2.encoder.subsampling_factor", 8);
    b.kv_i32("stt.cohere_v2.encoder.subsampling_channels", 8);
    b.kv_i32("stt.cohere_v2.decoder.n_layers", 1);
    b.kv_i32("stt.cohere_v2.decoder.d_model", 32);
    b.kv_i32("stt.cohere_v2.decoder.n_heads", 2);
    b.kv_i32("stt.cohere_v2.decoder.n_kv_heads", 1);
    b.kv_i32("stt.cohere_v2.decoder.head_dim", 16);
    b.kv_i32("stt.cohere_v2.decoder.cross_n_heads", 2);
    b.kv_i32("stt.cohere_v2.decoder.d_ff", 64);
    b.kv_i32("stt.cohere_v2.decoder.vocab_size", 12);
}

void test_parakeet_undersized_conv() {
    MiniGgufBuilder b;
    add_mini_hparams(b, {});
    // Undersized enc.pre_encode.conv.0.weight (expects 9 * 16 = 144 floats, given 4).
    b.tensor_f32("enc.pre_encode.conv.0.weight", {4}, {1.0f, 2.0f, 3.0f, 4.0f});
    check(load_throws(b, "tona_bad_parakeet_conv0.gguf"), "parakeet rejects undersized conv.0.weight");
}

void test_parakeet_hparam_invariants() {
    {
        MiniGgufBuilder b;
        add_mini_hparams(b, {});
        b.kv_i32("stt.parakeet.encoder.conv_kernel", 4);
        check(load_throws_with(b, "tona_bad_parakeet_even_conv.gguf", "invalid encoder dimensions"),
              "parakeet rejects even conv_kernel");
    }
    {
        MiniGgufBuilder b;
        add_mini_hparams(b, {});
        b.kv_i32("stt.parakeet.vad.context_kernel", 4);
        b.tensor_f32("vad.proj.weight", {1}, {0.0f});
        check(load_throws_with(b, "tona_bad_parakeet_even_vad.gguf", "invalid VAD"),
              "parakeet rejects even vad_ctx_kernel");
    }
    auto check_bad_seg = [](const char* key, float val, const char* file, const char* msg) {
        MiniGgufBuilder b;
        add_mini_hparams(b, {});
        b.kv_f32(key, val);
        check(load_throws_with(b, file, "invalid VAD"), msg);
    };
    check_bad_seg("stt.parakeet.segmenter.max_segment_seconds", std::numeric_limits<float>::quiet_NaN(),
                  "tona_bad_parakeet_nan_seg.gguf", "parakeet rejects NaN max_segment_s");
    check_bad_seg("stt.parakeet.segmenter.max_segment_seconds", std::numeric_limits<float>::infinity(),
                  "tona_bad_parakeet_inf_seg.gguf", "parakeet rejects +inf max_segment_s");
    check_bad_seg("stt.parakeet.segmenter.max_segment_seconds", 1e-6f, "tona_bad_parakeet_tiny_seg.gguf",
                  "parakeet rejects sub-sample max_segment_s");
    check_bad_seg("stt.parakeet.segmenter.scan_block_seconds", std::numeric_limits<float>::quiet_NaN(),
                  "tona_bad_parakeet_nan_scan.gguf", "parakeet rejects NaN scan_block_s");
    {
        MiniGgufBuilder b;
        add_mini_hparams(b, {});
        b.kv_i32_arr("stt.parakeet.tdt.durations", {-1, 1, 2});
        check(load_throws_with(b, "tona_bad_parakeet_neg_dur.gguf", "tdt.durations"),
              "parakeet rejects negative TDT duration");
    }
    {
        MiniGgufBuilder b;
        add_mini_hparams(b, {});
        b.kv_i32_arr("stt.parakeet.tdt.durations", {0, std::numeric_limits<int32_t>::max()});
        check(load_throws_with(b, "tona_bad_parakeet_max_dur.gguf", "tdt.durations"),
              "parakeet rejects INT_MAX TDT duration");
    }
    {
        MiniGgufBuilder b;
        add_mini_hparams(b, {});
        b.kv_i64_arr("stt.parakeet.tdt.durations", {0, 0x100000001LL});
        check(load_throws_with(b, "tona_bad_parakeet_i64_dur.gguf", "tdt.durations"),
              "parakeet rejects 64-bit TDT duration before narrowing");
    }
    {
        MiniGgufBuilder b;
        add_mini_hparams(b, {});
        b.kv_i32("stt.parakeet.joint.num_extra_outputs", 3);
        check(load_throws_with(b, "tona_bad_parakeet_dur_cnt.gguf", "num_extra_outputs"),
              "parakeet rejects durations.size() > num_extra_outputs");
    }
}

void test_cohere_undersized_conv() {
    MiniGgufBuilder b;
    add_base_cohere_hparams(b);
    b.tensor_f32("enc.pre_encode.conv.0.weight", {3}, {0.1f, 0.2f, 0.3f});
    check(load_throws(b, "tona_bad_cohere_conv0.gguf"), "cohere_v2 rejects undersized conv.0.weight");
}

void test_cohere_hparam_invariants() {
    auto run_case = [](auto&& mutate, const char* file, const char* needle, const char* msg) {
        MiniGgufBuilder b;
        add_base_cohere_hparams(b);
        mutate(b);
        check(load_throws_with(b, file, needle), msg);
    };
    run_case([](MiniGgufBuilder& b) { b.kv_i32("stt.cohere_v2.encoder.head_dim", 12); }, "tona_bad_c_ehd.gguf",
             "invalid encoder dimensions", "cohere_v2 rejects enc_n_heads * enc_head_dim != enc_d_model");
    run_case(
        [](MiniGgufBuilder& b) {
            b.kv_i32("stt.cohere_v2.encoder.d_model", 14);
            b.kv_i32("stt.cohere_v2.encoder.n_heads", 2);
            b.kv_i32("stt.cohere_v2.encoder.head_dim", 7);
        },
        "tona_bad_c_erope.gguf", "invalid encoder dimensions", "cohere_v2 rejects odd enc_head_dim");
    run_case([](MiniGgufBuilder& b) { b.kv_i32("stt.cohere_v2.encoder.conv_kernel", 4); }, "tona_bad_c_ek.gguf",
             "invalid encoder dimensions", "cohere_v2 rejects even conv_kernel");
    run_case([](MiniGgufBuilder& b) { b.kv_i32("stt.cohere_v2.decoder.head_dim", 12); }, "tona_bad_c_dhd.gguf",
             "invalid decoder", "cohere_v2 rejects dec_n_heads * dec_head_dim != dec_d_model");
    run_case([](MiniGgufBuilder& b) { b.kv_i32("stt.cohere_v2.decoder.cross_n_heads", 0); }, "tona_bad_c_cnh0.gguf",
             "invalid decoder", "cohere_v2 rejects non-positive dec_cross_n_heads");
    run_case([](MiniGgufBuilder& b) { b.kv_i32("stt.cohere_v2.decoder.cross_n_heads", 4); }, "tona_bad_c_cnh.gguf",
             "invalid decoder", "cohere_v2 rejects dec_cross_n_heads * dec_head_dim != dec_d_model");
    run_case(
        [](MiniGgufBuilder& b) {
            b.kv_i32("stt.cohere_v2.decoder.n_heads", 4);
            b.kv_i32("stt.cohere_v2.decoder.n_kv_heads", 3);
            b.kv_i32("stt.cohere_v2.decoder.head_dim", 8);
            b.kv_i32("stt.cohere_v2.decoder.cross_n_heads", 4);
        },
        "tona_bad_c_gqa.gguf", "invalid decoder", "cohere_v2 rejects dec_n_heads % dec_n_kv_heads != 0");
    run_case(
        [](MiniGgufBuilder& b) {
            b.kv_i32("stt.cohere_v2.decoder.d_model", 14);
            b.kv_i32("stt.cohere_v2.decoder.n_heads", 2);
            b.kv_i32("stt.cohere_v2.decoder.head_dim", 7);
            b.kv_i32("stt.cohere_v2.decoder.cross_n_heads", 2);
        },
        "tona_bad_c_drope.gguf", "invalid decoder", "cohere_v2 rejects odd dec_head_dim");
    run_case(
        [](MiniGgufBuilder& b) {
            b.tensor_f32("ts.boundary.enc_proj.weight", {1}, {0.0f});
            b.kv_i32("stt.cohere_v2.ts.boundary.kernel_size", 4);
        },
        "tona_bad_c_bk.gguf", "invalid boundary", "cohere_v2 rejects even ts_boundary_kernel");
    run_case(
        [](MiniGgufBuilder& b) {
            b.tensor_f32("ts.boundary.enc_proj.weight", {1}, {0.0f});
            b.kv_i32("stt.cohere_v2.ts.boundary.mel_proj_kernel", 4);
        },
        "tona_bad_c_bmk.gguf", "invalid boundary", "cohere_v2 rejects even ts_boundary_mel_kernel");
    run_case(
        [](MiniGgufBuilder& b) {
            b.tensor_f32("ts.boundary.enc_proj.weight", {1}, {0.0f});
            b.kv_i32_arr("stt.cohere_v2.ts.boundary.dilations", {1, 0, 4});
        },
        "tona_bad_c_bdil.gguf", "invalid boundary", "cohere_v2 rejects non-positive ts_boundary_dilations");
}

void test_cohere_decoder_rejects_1d_embed() {
    cohere_v2::CohereHparams hp;
    hp.dec_d_model = 4;
    hp.dec_n_heads = 1;
    hp.dec_n_kv_heads = 1;
    hp.dec_head_dim = 4;
    hp.dec_cross_n_heads = 1;
    hp.dec_d_ff = 8;
    hp.vocab_size = 4;
    hp.max_length = 8;
    hp.prefix_token_ids = {0};
    hp.default_style_token_id = 0;
    hp.auto_language_token_id = 0;

    std::vector<float> dummy(16, 0.0f);
    TensorInfo bad_embed;
    bad_embed.name = "dec.embed.token.weight";
    bad_embed.dims = {4};  // 1D instead of 2D [d_model, vocab_size]
    bad_embed.type = 0;
    bad_embed.data = reinterpret_cast<const uint8_t*>(dummy.data());
    bad_embed.bytes = dummy.size() * sizeof(float);

    cohere_v2::CohereWeights w;
    w.dec_embed_w = &bad_embed;
    w.dec_final_norm_w = dummy.data();

    bool threw = false;
    try {
        (void)cohere_v2::run_decoder_cpu(hp, w, dummy.data(), 1, "", 1);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "cohere_v2 decoder rejects 1D dec.embed.token.weight");
}

void test_nemotron_diar_bad_proj_shape() {
    MiniGgufBuilder b;
    add_mini_diar_hparams(b);
    // Expects [64, 32], provide wrong shape [32, 32].
    b.tensor_q8("enc.pre_encode.proj.weight", 32, 32, 0.25f);
    check(load_throws(b, "tona_bad_diar_proj.gguf"), "nemotron_diar rejects wrong pre_encode.proj shape");
}

void test_nemotron_diar_feat_in_mismatch() {
    MiniGgufBuilder b;
    add_mini_diar_hparams(b);
    b.kv_i32("stt.nemotron3_diar.encoder.feat_in", 4);
    check(load_throws_with(b, "tona_bad_diar_feat_in.gguf", "invalid model dimensions"),
          "nemotron_diar rejects feat_in != n_mels");
}

void test_cohere_layer_bounds() {
    auto check_case = [](auto&& mutate, const char* file, const char* needle, const char* msg) {
        MiniGgufBuilder b;
        add_base_cohere_hparams(b);
        mutate(b);
        check(load_throws_with(b, file, needle), msg);
    };
    check_case([](MiniGgufBuilder& b) { b.kv_i32("stt.cohere_v2.encoder.n_layers", 0x7FFFFFFF); },
               "tona_bad_c_huge_enc.gguf", "layer count", "cohere_v2 rejects huge enc_n_layers without OOM");
    check_case([](MiniGgufBuilder& b) { b.kv_i32("stt.cohere_v2.decoder.n_layers", 0x7FFFFFFF); },
               "tona_bad_c_huge_dec.gguf", "layer count", "cohere_v2 rejects huge dec_n_layers without OOM");
    check_case([](MiniGgufBuilder& b) { b.kv_u64("stt.cohere_v2.encoder.n_layers", 0x100000001ULL); },
               "tona_bad_c_u64_enc.gguf", "out of range", "cohere_v2 rejects uint64 > INT_MAX enc_n_layers");
    check_case(
        [](MiniGgufBuilder& b) { b.kv_i64("stt.cohere_v2.decoder.n_layers", std::numeric_limits<int64_t>::max()); },
        "tona_bad_c_i64_dec.gguf", "out of range", "cohere_v2 rejects INT64_MAX dec_n_layers");
    check_case(
        [](MiniGgufBuilder& b) {
            b.kv_u64("stt.cohere_v2.generation.max_length", 128);
            b.kv_str("stt.cohere_v2.chunk.energy_window_samples", "not-an-int");
        },
        "tona_bad_c_str_int.gguf", "layer count",
        "cohere_v2 accepts in-range u64, falls back on non-int key, and bounds layer count");
}

void test_parakeet_and_diar_layer_bounds() {
    auto check_p = [](auto&& mutate, const char* file, const char* needle, const char* msg) {
        MiniGgufBuilder b;
        add_mini_hparams(b, {});
        mutate(b);
        check(load_throws_with(b, file, needle), msg);
    };
    auto check_d = [](auto&& mutate, const char* file, const char* needle, const char* msg) {
        MiniGgufBuilder b;
        add_mini_diar_hparams(b);
        mutate(b);
        check(load_throws_with(b, file, needle), msg);
    };
    check_p([](MiniGgufBuilder& b) { b.kv_i32("stt.parakeet.encoder.n_layers", 0x7FFFFFFF); },
            "tona_bad_p_huge_enc.gguf", "layer count", "parakeet rejects huge encoder n_layers without OOM");
    check_p([](MiniGgufBuilder& b) { b.kv_i32("stt.parakeet.predictor.n_layers", 0x7FFFFFFF); },
            "tona_bad_p_huge_pred.gguf", "layer count", "parakeet rejects huge predictor n_layers without OOM");
    check_p([](MiniGgufBuilder& b) { b.kv_u64("stt.parakeet.encoder.n_layers", 0x100000001ULL); },
            "tona_bad_p_u64_enc.gguf", "out of range", "parakeet rejects uint64 > INT_MAX encoder n_layers");
    check_p(
        [](MiniGgufBuilder& b) { b.kv_i64("stt.parakeet.predictor.n_layers", std::numeric_limits<int64_t>::max()); },
        "tona_bad_p_i64_pred.gguf", "out of range", "parakeet rejects INT64_MAX predictor n_layers");
    check_d([](MiniGgufBuilder& b) { b.kv_i32("stt.nemotron3_diar.encoder.n_layers", 0x7FFFFFFF); },
            "tona_bad_d_huge_enc.gguf", "layer count", "nemotron_diar rejects huge encoder n_layers without OOM");
    check_d([](MiniGgufBuilder& b) { b.kv_u64("stt.nemotron3_diar.encoder.n_layers", 0x100000001ULL); },
            "tona_bad_d_u64_enc.gguf", "out of range", "nemotron_diar rejects uint64 > INT_MAX encoder n_layers");
    check_d(
        [](MiniGgufBuilder& b) {
            b.kv_i64("stt.nemotron3_diar.encoder.n_layers", std::numeric_limits<int64_t>::max());
        },
        "tona_bad_d_i64_enc.gguf", "out of range", "nemotron_diar rejects INT64_MAX encoder n_layers");
}

void test_audio_overflow_guards() {
    auto check_parakeet_seg = [](const char* key, float val, const char* file, const char* msg) {
        MiniGgufBuilder b;
        add_mini_hparams(b, {});
        b.kv_f32(key, val);
        check(load_throws_with(b, file, "invalid VAD"), msg);
    };
    check_parakeet_seg("stt.parakeet.segmenter.max_segment_seconds", 1e35f, "tona_bad_p_huge_max_seg.gguf",
                       "parakeet rejects huge max_segment_seconds");
    check_parakeet_seg("stt.parakeet.segmenter.scan_block_seconds", 1e35f, "tona_bad_p_huge_scan_seg.gguf",
                       "parakeet rejects huge scan_block_seconds");
    check_parakeet_seg("stt.parakeet.segmenter.min_segment_seconds", 1e35f, "tona_bad_p_huge_min_seg.gguf",
                       "parakeet rejects huge min_segment_seconds");
    check_parakeet_seg("stt.parakeet.segmenter.min_pause_seconds", 1e35f, "tona_bad_p_huge_pause_seg.gguf",
                       "parakeet rejects huge min_pause_seconds");

    for (int hop : {268436, 536873, 268435456}) {
        MiniGgufBuilder b;
        add_mini_hparams(b, {});
        b.kv_i32("stt.frontend.hop_length", hop);
        check(load_throws_with(b, "tona_bad_p_hop_ovf.gguf", "derived frame_ms"),
              "parakeet rejects overflowing hop_length cleanly");
    }
    {
        MiniGgufBuilder b;
        add_base_cohere_hparams(b);
        b.kv_i32("stt.frontend.hop_length", 2147484);
        check(load_throws_with(b, "tona_bad_c_hop_ovf.gguf", "invalid frontend"),
              "cohere_v2 rejects overflowing hop_length cleanly");
    }
    {
        MiniGgufBuilder b;
        add_base_cohere_hparams(b);
        b.tensor_f32("ts.boundary.enc_proj.weight", {1}, {0.0f});
        b.kv_i32_arr("stt.cohere_v2.ts.boundary.dilations", {1073741825});
        check(load_throws_with(b, "tona_bad_c_bdil_ovf.gguf", "invalid boundary"),
              "cohere_v2 rejects overflowing ts.boundary.dilations cleanly");
    }
    {
        MiniGgufBuilder b;
        add_base_cohere_hparams(b);
        b.tensor_f32("ts.boundary.enc_proj.weight", {1}, {0.0f});
        b.kv_i64_arr("stt.cohere_v2.ts.boundary.dilations", {0x100000001LL});
        check(load_throws_with(b, "tona_bad_c_bdil_i64.gguf", "out of range"),
              "cohere_v2 rejects 64-bit ts.boundary.dilations before narrowing");
    }
    {
        MiniGgufBuilder b;
        add_mini_diar_hparams(b);
        b.kv_i32("stt.nemotron3_diar.output_hop", 2147484);
        check(load_throws_with(b, "tona_bad_d_hop_ovf.gguf", "invalid frontend"),
              "nemotron_diar rejects overflowing output_hop cleanly");
    }
}

void test_cohere_metadata_bounds() {
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    constexpr int32_t kImax = std::numeric_limits<int32_t>::max();
    constexpr int32_t kImin = std::numeric_limits<int32_t>::min();
    auto check_i32 = [](const char* key, int32_t v, const char* needle, const char* msg) {
        MiniGgufBuilder b;
        add_base_cohere_hparams(b);
        b.kv_i32(key, v);
        check(load_throws_with(b, "tona_bad_c_i32.gguf", needle), msg);
    };
    auto check_f32 = [](const char* key, float v, const char* needle, const char* msg) {
        MiniGgufBuilder b;
        add_base_cohere_hparams(b);
        b.kv_f32(key, v);
        check(load_throws_with(b, "tona_bad_c_f32.gguf", needle), msg);
    };
    check_i32("stt.cohere_v2.ts.window_frames", kImax, "invalid timestamp",
              "cohere_v2 rejects INT_MAX ts.window_frames");
    check_i32("stt.cohere_v2.ts.window_frames", kImin, "invalid timestamp",
              "cohere_v2 rejects INT_MIN ts.window_frames");
    check_i32("stt.cohere_v2.ts.subsampling_factor", kImax, "invalid timestamp",
              "cohere_v2 rejects INT_MAX ts.subsampling_factor");
    check_i32("stt.cohere_v2.generation.max_length", kImax, "invalid decoder",
              "cohere_v2 rejects INT_MAX generation.max_length");
    check_i32("stt.cohere_v2.generation.max_length", 0, "invalid decoder", "cohere_v2 rejects 0 generation.max_length");
    check_i32("stt.cohere_v2.chunk.energy_window_samples", 0, "invalid chunker",
              "cohere_v2 rejects 0 energy_window_samples");
    check_i32("stt.cohere_v2.chunk.energy_window_samples", kImax, "invalid chunker",
              "cohere_v2 rejects INT_MAX energy_window_samples");
    for (float bad : {kNan, kInf, 0.0f, -1.0f, 1e30f}) {
        check_f32("stt.cohere_v2.chunk.max_audio_clip_s", bad, "invalid chunker",
                  "cohere_v2 rejects invalid max_audio_clip_s");
    }
    for (float bad : {kNan, -1.0f, 35.0f}) {
        check_f32("stt.cohere_v2.chunk.overlap_s", bad, "invalid chunker", "cohere_v2 rejects invalid overlap_s");
    }
    check_f32("stt.cohere_v2.encoder.rope_theta", kNan, "invalid encoder", "cohere_v2 rejects NaN encoder rope_theta");
    check_f32("stt.cohere_v2.ts.penalty", kNan, "invalid timestamp", "cohere_v2 rejects NaN ts.penalty");
    check_f32("stt.cohere_v2.frontend.log_zero_guard", 0.0f, "invalid frontend", "cohere_v2 rejects 0 log_zero_guard");
    check_i32("stt.frontend.n_fft", 500, "invalid frontend", "cohere_v2 rejects non-power-of-two n_fft");
}

void test_nemotron_and_parakeet_metadata_bounds() {
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    constexpr int32_t kImax = std::numeric_limits<int32_t>::max();
    constexpr int32_t kImin = std::numeric_limits<int32_t>::min();
    auto check_di32 = [](const char* key, int32_t v, const char* needle, const char* msg) {
        MiniGgufBuilder b;
        add_mini_diar_hparams(b);
        b.kv_i32(key, v);
        check(load_throws_with(b, "tona_bad_d_i32.gguf", needle), msg);
    };
    auto check_df32 = [](const char* key, float v, const char* needle, const char* msg) {
        MiniGgufBuilder b;
        add_mini_diar_hparams(b);
        b.kv_f32(key, v);
        check(load_throws_with(b, "tona_bad_d_f32.gguf", needle), msg);
    };
    for (float bad : {kNan, kInf, 1e30f, -0.1f, 1.5f}) {
        check_df32("stt.nemotron3_diar.encoder.rotary_fraction", bad, "RoPE",
                   "nemotron_diar rejects invalid rotary_fraction");
    }
    for (float bad : {kNan, 0.0f, -1.0f}) {
        check_df32("stt.nemotron3_diar.encoder.rope_base", bad, "RoPE", "nemotron_diar rejects invalid rope_base");
    }
    for (int32_t bad : {kImin, kImax, 5}) {
        check_di32("stt.nemotron3_diar.aosc.spkcache_sil_frames_per_spk", bad, "invalid AOSC",
                   "nemotron_diar rejects invalid spkcache_sil_frames_per_spk");
    }
    for (const char* k : {"stt.nemotron3_diar.aosc.strong_boost_rate", "stt.nemotron3_diar.aosc.weak_boost_rate",
                          "stt.nemotron3_diar.aosc.min_pos_scores_rate"}) {
        for (float bad : {kNan, 1e30f, -0.1f}) {
            check_df32(k, bad, "invalid AOSC", "nemotron_diar rejects invalid AOSC boost/pos rate");
        }
    }
    check_df32("stt.nemotron3_diar.aosc.pred_score_threshold", kNan, "invalid AOSC",
               "nemotron_diar rejects NaN pred_score_threshold");
    check_di32("stt.nemotron3_diar.upsample_factor", 1000000, "invalid model dimensions",
               "nemotron_diar rejects huge upsample_factor");
    check_di32("stt.nemotron3_diar.stream.spkcache_update_period", 0, "invalid streaming",
               "nemotron_diar rejects 0 spkcache_update_period");
    {
        MiniGgufBuilder b;
        add_mini_hparams(b, {});
        b.kv_f32("stt.parakeet.vad.speech_threshold", kNan);
        check(load_throws_with(b, "tona_bad_p_vad_thr.gguf", "invalid VAD"),
              "parakeet rejects NaN vad.speech_threshold");
    }
    {
        MiniGgufBuilder b;
        add_mini_hparams(b, {});
        b.kv_f32("stt.frontend.f_max", 20000.0f);
        check(load_throws_with(b, "tona_bad_p_fmax.gguf", "invalid frontend"), "parakeet rejects f_max above Nyquist");
    }
}

}  // namespace

int main() {
    test_parakeet_undersized_conv();
    test_parakeet_hparam_invariants();
    test_cohere_undersized_conv();
    test_cohere_hparam_invariants();
    test_cohere_decoder_rejects_1d_embed();
    test_nemotron_diar_bad_proj_shape();
    test_nemotron_diar_feat_in_mismatch();
    test_cohere_layer_bounds();
    test_parakeet_and_diar_layer_bounds();
    test_audio_overflow_guards();
    test_cohere_metadata_bounds();
    test_nemotron_and_parakeet_metadata_bounds();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_audio_gguf_validation: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_audio_gguf_validation: ok\n");
    return 0;
}
