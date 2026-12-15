// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Synthetic tiny Nemotron-3-Diarization GGUF end-to-end test: feature stacking, RoPE Transformer, subpixel upsampler,
// AOSC cache rollover, hysteresis turn extraction, and 1 vs 4 thread determinism.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "models/audio/nemotron_diar/aosc.h"
#include "models/audio/nemotron_diar/encoder_cpu.h"
#include "models/audio/nemotron_diar/model.h"
#include "models/audio/registry.h"
#include "models/audio/tests/mini_nemotron_diar_fixture.h"

namespace {

using namespace tona;
using namespace tona::models::audio;
using namespace tona::models::audio::nemotron_diar;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void test_aosc_compression_and_rollover() {
    NemotronDiarHparams hp;
    hp.d_model = 4;
    hp.max_speakers = 2;
    hp.spkcache_len = 8;  // 2 speakers * (3 speech + 1 sil)
    hp.spkcache_sil_frames_per_spk = 1;
    hp.fifo_len = 4;
    hp.chunk_len = 6;
    hp.chunk_right_context = 2;
    hp.spkcache_update_period = 6;

    const AoscState zero_sil = init_aosc_state(hp, nullptr);
    check(zero_sil.mean_sil_emb.size() == 4 && zero_sil.mean_sil_emb[0] == 0.0f,
          "init_aosc_state handles null sil_emb");

    const std::vector<float> sil = {0.0f, 0.0f, 0.0f, 99.0f};
    AoscState state = init_aosc_state(hp, sil.data());
    // Fill 12 frames: first 6 strong speaker 0, next 6 strong speaker 1.
    state.spkcache_frames = 12;
    state.spkcache.resize(size_t{12} * 4);
    state.spkcache_preds.assign(size_t{12} * 2, 0.0f);
    for (int t = 0; t < 12; ++t) {
        state.spkcache[static_cast<size_t>(t) * 4] = static_cast<float>(t);
        if (t < 6) {
            state.spkcache_preds[static_cast<size_t>(t) * 2 + 0] = 0.85f + 0.02f * static_cast<float>(t);
            state.spkcache_preds[static_cast<size_t>(t) * 2 + 1] = 0.02f;
        } else {
            state.spkcache_preds[static_cast<size_t>(t) * 2 + 0] = 0.02f;
            state.spkcache_preds[static_cast<size_t>(t) * 2 + 1] = 0.85f + 0.02f * static_cast<float>(t - 6);
        }
    }
    compress_spkcache(hp, state, 6);
    check(state.spkcache_frames == 8, "compress_spkcache clamps length to spkcache_len");

    int sil_count = 0;
    int spk0_pos = -1;
    int spk1_pos = -1;
    for (int i = 0; i < 8; ++i) {
        const float marker = state.spkcache[static_cast<size_t>(i) * 4 + 3];
        if (marker > 50.0f) {
            ++sil_count;
        } else {
            const float f = state.spkcache[static_cast<size_t>(i) * 4];
            if (f < 6.0f) spk0_pos = std::max(spk0_pos, i);
            if (f >= 6.0f && spk1_pos < 0) spk1_pos = i;
        }
    }
    check(sil_count == 2, "compress_spkcache inserts one silence separator per speaker");
    check(spk0_pos >= 0 && spk1_pos > spk0_pos, "compress_spkcache preserves speaker arrival order");

    // Exercise silence profile update and low-score fallback when few positive frames exist.
    AoscState sparse = init_aosc_state(hp, sil.data());
    std::vector<float> chunk_emb(size_t{10} * 4, 2.0f);
    std::vector<float> preds_80ms(size_t{10} * 2, 0.05f);  // sum < sil_threshold -> updates mean_sil_emb
    preds_80ms[0] = 0.35f;
    preds_80ms[1] = 0.35f;  // overlapping frame (score <= 0)
    update_aosc_state(hp, sparse, AoscUpdateArgs{chunk_emb.data(), 10, preds_80ms.data(), 0, 0});
    check(sparse.n_sil_frames > 0, "update_aosc_state updates running silence profile on quiet frames");
    check(sparse.spkcache_frames <= hp.spkcache_len, "sparse update keeps cache bounded");
}

void test_hysteresis_span_extraction() {
    std::vector<float> probs(size_t{100} * 2, 0.05f);
    for (int t = 10; t < 30; ++t) probs[static_cast<size_t>(t) * 2 + 0] = 0.9f;
    for (int t = 35; t < 60; ++t) probs[static_cast<size_t>(t) * 2 + 0] = 0.85f;
    for (int t = 80; t < 85; ++t) probs[static_cast<size_t>(t) * 2 + 0] = 0.9f;
    for (int t = 40; t < 50; ++t) probs[static_cast<size_t>(t) * 2 + 1] = 0.8f;
    for (int t = 50; t < 70; ++t) probs[static_cast<size_t>(t) * 2 + 1] = 0.45f;

    HysteresisConfig cfg;
    cfg.onset = 0.6f;
    cfg.offset = 0.4f;
    cfg.min_duration_on_ms = 100;
    cfg.min_duration_off_ms = 150;
    const auto spans = extract_speaker_spans(probs.data(), 100, 2, cfg);
    check(spans.size() == 2, "hysteresis merges short gap, drops short blip, keeps both speakers");
    if (spans.size() == 2) {
        check(spans[0].speaker_id == 1 && spans[0].start_ms == 100 && spans[0].end_ms == 600,
              "speaker 1 bridged span matches [100, 600] ms");
        check(spans[1].speaker_id == 2 && spans[1].start_ms == 400 && spans[1].end_ms == 700,
              "speaker 2 hysteresis span matches [400, 700] ms");
    }
    check(extract_speaker_spans(nullptr, 0, 2, cfg).empty(), "empty probability input yields no spans");
}

void test_synthetic_end_to_end_and_determinism() {
    const std::filesystem::path tmp_path = std::filesystem::temp_directory_path() / "tona_test_nemotron_diar_mini.gguf";
    test::write_mini_nemotron_diar_gguf(tmp_path.string());

    auto model = load_cpu_model(tmp_path.string());
    check(model != nullptr, "load_cpu_model loads nemotron3_diar GGUF");
    check(model->architecture() == "nemotron3_diar", "architecture() == nemotron3_diar");
    check(model->backend() == "cpu", "backend() == cpu");
    check(model->role() == AudioRole::Diarization, "role() == AudioRole::Diarization");

    const auto* diar = dynamic_cast<const NemotronDiarModel*>(model.get());
    check(diar != nullptr, "loaded model is NemotronDiarModel");
    int f0 = -1;
    check(diar->predict_frame_probs(nullptr, 0, 1, f0).empty() && f0 == 0, "empty pcm returns empty probabilities");
    check(model->diarize(nullptr, 0, AudioRunOptions{}).empty(), "empty pcm returns no spans");

    // 2.0 s of 16 kHz audio -> 200 mel frames -> 50 80ms-equivalent frames -> 5 chunks -> triggers AOSC compression.
    std::vector<float> pcm(32000);
    for (size_t i = 0; i < pcm.size(); ++i) {
        const float t = static_cast<float>(i) / 16000.0f;
        pcm[i] = 0.25f * std::sin(2.0f * 3.14159265f * 260.0f * t) + 0.12f * std::cos(2.0f * 3.14159265f * 680.0f * t);
    }

    int f1 = 0;
    int f4 = 0;
    const std::vector<float> p1 = diar->predict_frame_probs(pcm.data(), pcm.size(), 1, f1);
    const std::vector<float> p4 = diar->predict_frame_probs(pcm.data(), pcm.size(), 4, f4);
    check(f1 == 200 && f4 == 200, "10 ms output frame count matches upsampled sequence");
    check(p1.size() == p4.size() && p1.size() == size_t{200} * 4, "probability tensor size matches");

    bool finite = true;
    bool bit_exact = (p1.size() == p4.size());
    for (size_t i = 0; i < p1.size(); ++i) {
        if (!std::isfinite(p1[i]) || p1[i] < 0.0f || p1[i] > 1.0f) finite = false;
        if (std::bit_cast<uint32_t>(p1[i]) != std::bit_cast<uint32_t>(p4[i])) bit_exact = false;
    }
    check(finite, "all predicted probabilities are finite and in [0, 1]");
    check(bit_exact, "1-thread and 4-thread raw probabilities are bit-identical");

    AudioRunOptions o1;
    o1.n_threads = 1;
    o1.deterministic = true;
    AudioRunOptions o4;
    o4.n_threads = 4;
    o4.deterministic = true;
    const auto s1 = model->diarize(pcm.data(), pcm.size(), o1);
    const auto s4 = model->diarize(pcm.data(), pcm.size(), o4);
    check(!s1.empty(), "synthetic diarization emits at least one speaker span");
    check(s1.size() == s4.size(), "1-thread and 4-thread span counts match");
    for (size_t i = 0; i < std::min(s1.size(), s4.size()); ++i) {
        check(s1[i].speaker_id == s4[i].speaker_id && s1[i].start_ms == s4[i].start_ms && s1[i].end_ms == s4[i].end_ms,
              "1-thread and 4-thread spans match identically");
    }

    // Empty slice and empty mel guard checks.
    int zero_enc = -1;
    check(pre_encode_cpu(diar->hparams(), diar->weights(), dsp::MelSpectrogram{}, zero_enc, 1).empty() && zero_enc == 0,
          "pre_encode_cpu handles empty mel");
    check(run_encoder_and_head_cpu(diar->hparams(), diar->weights(), nullptr, 0, EncoderHeadSlice{0, 0}, 1).empty(),
          "run_encoder_and_head_cpu handles empty sequence");

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
}

void test_pre_encode_chunked_parity() {
    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "tona_test_nemotron_diar_chunked.gguf";
    test::write_mini_nemotron_diar_gguf(tmp_path.string());
    auto model = load_cpu_model(tmp_path.string());
    const auto* diar = dynamic_cast<const NemotronDiarModel*>(model.get());
    check(diar != nullptr, "loaded model for chunked pre_encode test");
    if (!diar) return;

    // Multi-chunk pre_encode_cpu (> 512 80ms frames) matches standalone tail slice bit-identically.
    const int s = diar->hparams().subsampling_factor;
    const int n_mels = diar->hparams().feat_in;
    dsp::MelSpectrogram big_mel;
    big_mel.n_mels = n_mels;
    big_mel.n_frames = 600 * s;
    big_mel.data.resize(static_cast<size_t>(big_mel.n_frames) * n_mels);
    for (size_t i = 0; i < big_mel.data.size(); ++i) big_mel.data[i] = std::sin(0.01f * static_cast<float>(i));
    int big_t = 0;
    const auto big_emb = pre_encode_cpu(diar->hparams(), diar->weights(), big_mel, big_t, 2);
    dsp::MelSpectrogram tail_mel;
    tail_mel.n_mels = n_mels;
    tail_mel.n_frames = 88 * s;
    tail_mel.data.assign(big_mel.data.begin() + static_cast<ptrdiff_t>(512) * s * n_mels, big_mel.data.end());
    int tail_t = 0;
    const auto tail_emb = pre_encode_cpu(diar->hparams(), diar->weights(), tail_mel, tail_t, 2);
    check(big_t == 600 && tail_t == 88, "chunked pre_encode_cpu frame counts match");
    bool chunk_exact = true;
    const size_t tail_off = static_cast<size_t>(512) * diar->hparams().d_model;
    for (size_t i = 0; i < tail_emb.size(); ++i) {
        if (std::bit_cast<uint32_t>(big_emb[tail_off + i]) != std::bit_cast<uint32_t>(tail_emb[i])) chunk_exact = false;
    }
    check(chunk_exact, "chunked pre_encode_cpu tail matches standalone slice bit-identically");
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
}

void test_invalid_gguf_rejected() {
    const std::filesystem::path bad_path = std::filesystem::temp_directory_path() / "tona_test_nemotron_diar_bad.gguf";
    test::MiniGgufBuilder b;
    b.kv_str("general.architecture", "nemotron3_diar");
    b.kv_i32("stt.nemotron3_diar.encoder.d_model", 32);
    b.kv_i32("stt.nemotron3_diar.encoder.n_heads", 3);  // invalid: not divisible
    b.write(bad_path.string());

    bool threw = false;
    try {
        (void)load_cpu_model(bad_path.string());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "load_cpu_model rejects invalid nemotron3_diar hparams");
    std::error_code ec;
    std::filesystem::remove(bad_path, ec);

    // Invalid sample_rate / output_hop rejected at load.
    const std::filesystem::path bad_sr = std::filesystem::temp_directory_path() / "tona_test_nemotron_diar_bad_sr.gguf";
    test::MiniGgufBuilder b2;
    b2.kv_str("general.architecture", "nemotron3_diar");
    b2.kv_i32("stt.frontend.sample_rate", 0);
    b2.write(bad_sr.string());
    bool threw_sr = false;
    try {
        (void)load_cpu_model(bad_sr.string());
    } catch (const std::runtime_error&) {
        threw_sr = true;
    }
    check(threw_sr, "load_cpu_model rejects sample_rate <= 0");
    std::filesystem::remove(bad_sr, ec);
}

void test_aosc_rejects_nan_predictions() {
    NemotronDiarHparams hp;
    hp.d_model = 4;
    hp.max_speakers = 2;
    hp.spkcache_len = 8;
    hp.spkcache_sil_frames_per_spk = 1;

    const std::vector<float> sil(4, 0.0f);
    AoscState state = init_aosc_state(hp, sil.data());
    state.spkcache_frames = 12;
    state.spkcache.assign(size_t{12} * 4, 1.0f);
    state.spkcache_preds.assign(size_t{12} * 2, 0.1f);
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    for (int t = 0; t < 12; ++t) {
        if (t % 3 == 0) {
            state.spkcache_preds[static_cast<size_t>(t) * 2] = nan_v;
        } else {
            state.spkcache_preds[static_cast<size_t>(t) * 2 + (t % 2)] = 0.8f;
        }
    }
    compress_spkcache(hp, state, 6);
    check(state.spkcache_frames == 8, "compress_spkcache handles NaN predictions without UB");
    bool all_emb_finite = true;
    for (float v : state.spkcache) all_emb_finite = all_emb_finite && std::isfinite(v);
    check(all_emb_finite, "compressed speaker cache embeddings remain finite with NaN inputs");
}

void test_aosc_and_upsample_overflow_guards() {
    NemotronDiarHparams hp;
    hp.d_model = 4;
    hp.max_speakers = 2;
    hp.spkcache_len = 8;
    const std::vector<float> sil(4, 0.0f);
    for (int bad_sil : {std::numeric_limits<int>::min(), std::numeric_limits<int>::max()}) {
        hp.spkcache_sil_frames_per_spk = bad_sil;
        hp.strong_boost_rate = std::numeric_limits<float>::quiet_NaN();
        hp.weak_boost_rate = 1e30f;
        hp.min_pos_scores_rate = 1e30f;
        AoscState st = init_aosc_state(hp, sil.data());
        st.spkcache_frames = 10;
        st.spkcache.assign(size_t{10} * 4, 0.5f);
        st.spkcache_preds.assign(size_t{10} * 2, 0.7f);
        compress_spkcache(hp, st, 4);
        check(st.spkcache_frames == 8, "compress_spkcache guards extreme sil_frames and boost rates without UB");
    }

    hp.upsample_factor = 10000;
    hp.chunk_len = 12;
    int out_frames = 0;
    bool threw_aosc = false;
    try {
        (void)run_streaming_aosc(
            hp, sil.data(), sil.data(), 1000000, [](const float*, int, int, int) { return std::vector<float>{}; },
            out_frames);
    } catch (const std::runtime_error&) {
        threw_aosc = true;
    }
    check(threw_aosc, "run_streaming_aosc rejects overflowing total_frames_80ms * upsample_factor");
}

}  // namespace

int main() {
    test_aosc_compression_and_rollover();
    test_hysteresis_span_extraction();
    test_synthetic_end_to_end_and_determinism();
    test_pre_encode_chunked_parity();
    test_invalid_gguf_rejected();
    test_aosc_rejects_nan_predictions();
    test_aosc_and_upsample_overflow_guards();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_nemotron_diar_mini: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_nemotron_diar_mini: ok\n");
    return 0;
}
