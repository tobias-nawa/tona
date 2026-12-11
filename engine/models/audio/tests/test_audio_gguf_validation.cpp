// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Regression tests verifying audio GGUF loaders reject undersized or malformed tensor shapes cleanly.
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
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

bool load_throws(const MiniGgufBuilder& b, const char* filename) {
    const std::string path = (std::filesystem::temp_directory_path() / filename).string();
    b.write(path);
    bool threw = false;
    try {
        (void)load_cpu_model(path);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return threw;
}

void test_parakeet_undersized_conv() {
    MiniGgufBuilder b;
    add_mini_hparams(b, {});
    // Undersized enc.pre_encode.conv.0.weight (expects 9 * 16 = 144 floats, given 4).
    b.tensor_f32("enc.pre_encode.conv.0.weight", {4}, {1.0f, 2.0f, 3.0f, 4.0f});
    check(load_throws(b, "tona_bad_parakeet_conv0.gguf"), "parakeet rejects undersized conv.0.weight");
}

void test_cohere_undersized_conv() {
    MiniGgufBuilder b;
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
    b.kv_i32("stt.cohere_v2.decoder.d_ff", 64);
    b.kv_i32("stt.cohere_v2.decoder.vocab_size", 12);
    b.tensor_f32("enc.pre_encode.conv.0.weight", {3}, {0.1f, 0.2f, 0.3f});
    check(load_throws(b, "tona_bad_cohere_conv0.gguf"), "cohere_v2 rejects undersized conv.0.weight");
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

}  // namespace

int main() {
    test_parakeet_undersized_conv();
    test_cohere_undersized_conv();
    test_cohere_decoder_rejects_1d_embed();
    test_nemotron_diar_bad_proj_shape();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_audio_gguf_validation: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_audio_gguf_validation: ok\n");
    return 0;
}
