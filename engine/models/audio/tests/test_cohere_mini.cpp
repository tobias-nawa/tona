// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Synthetic tiny Cohere Transcribe 2.0 GGUF end-to-end test: GGUF load, subsampler, Conformer encoder,
// GQA + Cross-Attn decoder, Layer-8 CTC + Layer-24 boundary timestamps, chunker/stitcher, mixed-quantization
// decoder cross-attention K/V, and 1 vs 4 thread determinism.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "models/audio/cohere_v2/chunker.h"
#include "models/audio/cohere_v2/model.h"
#include "models/audio/cohere_v2/timestamps.h"
#include "models/audio/registry.h"
#include "models/audio/tests/mini_cohere_fixture.h"

namespace {

using namespace tona;
using namespace tona::models::audio;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void test_chunker_and_stitcher() {
    // 5.0 s signal with silence around 1.8 s so chunker centers cut near 1.8 s.
    std::vector<float> pcm(size_t{5} * 16000, 0.3f);
    for (size_t i = static_cast<size_t>(1.7 * 16000); i < static_cast<size_t>(1.9 * 16000); ++i) {
        pcm[i] = 0.0f;
    }
    cohere_v2::ChunkerConfig cfg{16000, 2.0f, 0.4f, 160};
    const auto spans = cohere_v2::plan_energy_chunks(pcm.data(), pcm.size(), cfg);
    check(spans.size() >= 3, "chunker produces multiple chunks for 5s audio with 2s max clip");
    check(spans[0].cut_sample >= static_cast<size_t>(1.65 * 16000) &&
              spans[0].cut_sample <= static_cast<size_t>(1.95 * 16000),
          "chunker places first quiet cut inside silent gap");

    // Stitch overlapping chunks sharing "quick brown"
    cohere_v2::ChunkResult c0;
    c0.start_ms = 0;
    c0.end_ms = 2000;
    c0.cut_ms = 1800;
    c0.words = {{"The", 100, 300}, {"quick", 1500, 1750}, {"brown", 1760, 1980}};
    c0.text = "The quick brown";

    cohere_v2::ChunkResult c1;
    c1.start_ms = 1600;
    c1.end_ms = 3600;
    c1.cut_ms = 0;
    c1.words = {{"quick", 1610, 1770}, {"brown", 1780, 2000}, {"fox", 2050, 2400}};
    c1.text = "quick brown fox";

    std::string merged;
    std::vector<AudioWord> words;
    cohere_v2::stitch_chunk_results({c0, c1}, false, merged, words);
    check(merged == "The quick brown fox", "stitcher deduplicates overlapping boundary words");
    check(words.size() == 4, "stitcher preserves 4 unique words");

    // Direct-caller overflow / NaN guards in plan_energy_chunks.
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    for (float bad_clip : {kNan, kInf, -1.0f, 1e30f}) {
        const auto s = cohere_v2::plan_energy_chunks(pcm.data(), pcm.size(), {16000, bad_clip, kNan, -5});
        check(s.size() == 1 && s[0].start == 0 && s[0].end == pcm.size(),
              "plan_energy_chunks guards extreme/NaN max_clip_s and overlap_s cleanly");
    }
    const auto s_neg_ov = cohere_v2::plan_energy_chunks(pcm.data(), pcm.size(), {16000, 2.0f, -1.0f, 0});
    check(s_neg_ov.size() >= 3, "plan_energy_chunks guards negative overlap_s and zero energy_window_samples");
}

void test_timestamp_overflow_guards(const cohere_v2::CohereV2Model& model, const std::vector<float>& pcm) {
    dsp::MelConfig mcfg;
    mcfg.sample_rate = model.hparams().sample_rate;
    mcfg.n_fft = model.hparams().n_fft;
    mcfg.win_length = model.hparams().win_length;
    mcfg.hop_length = model.hparams().hop_length;
    mcfg.n_mels = model.hparams().n_mels;
    mcfg.custom_window = model.weights().frontend_window;
    mcfg.custom_mel_fb = model.weights().frontend_mel_fb;
    const dsp::MelSpectrogram mel = dsp::compute_mel_spectrogram(pcm.data(), pcm.size(), mcfg);
    const cohere_v2::EncoderOutput enc = cohere_v2::run_encoder_cpu(model.hparams(), model.weights(), mel, true, 1);
    const std::vector<int32_t> toks = {10, 11};
    const std::string lang = "en";

    for (int win : {std::numeric_limits<int>::max(), std::numeric_limits<int>::min()}) {
        cohere_v2::CohereHparams hp = model.hparams();
        hp.ts_window_frames = win;
        const auto words = cohere_v2::align_word_timestamps(hp, model.weights(),
                                                            cohere_v2::TimestampInput{&toks, &enc, &mel, &lang, 0, 1});
        check(words.size() == 2, "align_word_timestamps handles extreme ts_window_frames without signed overflow");
    }
    {
        cohere_v2::CohereHparams hp = model.hparams();
        hp.has_boundary = false;
        hp.ts_subsampling_factor = std::numeric_limits<int>::max();
        const auto words = cohere_v2::align_word_timestamps(hp, model.weights(),
                                                            cohere_v2::TimestampInput{&toks, &enc, &mel, &lang, 0, 1});
        check(words.size() == 2, "words_to_coarse_10ms handles INT_MAX ts_subsampling_factor without signed overflow");
    }
}

void test_mixed_quant_cross_kv(const std::vector<float>& pcm, const AudioRunOptions& opts, const AudioTranscript& ref) {
    for (uint32_t block0_type : {uint32_t{1}, uint32_t{0}}) {
        const std::filesystem::path mixed_path = std::filesystem::temp_directory_path() /
                                                 ("tona_cohere_mini_mixed_" + std::to_string(block0_type) + ".gguf");
        test::build_tiny_cohere_gguf(mixed_path.string(), block0_type);

        auto model = load_cpu_model(mixed_path.string());
        check(model != nullptr, "mixed-quant cohere_v2 model loads");
        const AudioTranscript mixed = model->transcribe(pcm.data(), pcm.size(), opts);
        check(mixed.text == ref.text, "mixed-quant block0 F16/F32 + block1 Q8_0 cross K/V matches reference text");
        check(mixed.words.size() == ref.words.size(), "mixed-quant cross K/V matches reference word count");
        for (size_t i = 0; i < std::min(mixed.words.size(), ref.words.size()); ++i) {
            check(mixed.words[i].text == ref.words[i].text && mixed.words[i].start_ms == ref.words[i].start_ms &&
                      mixed.words[i].end_ms == ref.words[i].end_ms,
                  "mixed-quant cross K/V matches reference word timestamps");
        }

        std::error_code ec;
        std::filesystem::remove(mixed_path, ec);
    }
}

}  // namespace

int main() {
    test_chunker_and_stitcher();

    const std::filesystem::path gguf_path = std::filesystem::temp_directory_path() / "tona_cohere_mini_test.gguf";
    test::build_tiny_cohere_gguf(gguf_path.string());

    auto model = load_cpu_model(gguf_path.string());
    check(model != nullptr, "load_cpu_model returns non-null cohere_v2 model");
    check(model->architecture() == "cohere_v2", "architecture() == cohere_v2");
    check(model->backend() == "cpu", "backend() == cpu");
    check(model->role() == AudioRole::Asr, "role() == Asr");

    // Short 1.0 s clip
    std::vector<float> pcm(16000, 0.0f);
    for (size_t i = 0; i < pcm.size(); ++i) {
        pcm[i] = 0.25f * std::sin(2.0f * 3.14159265f * 300.0f * static_cast<float>(i) / 16000.0f);
    }

    AudioRunOptions o1;
    o1.language = "en";
    o1.n_threads = 1;
    o1.deterministic = true;
    o1.word_timestamps = true;
    const AudioTranscript t1 = model->transcribe(pcm.data(), pcm.size(), o1);
    check(!t1.text.empty(), "tiny cohere_v2 produces non-empty transcript");
    check(t1.language == "en", "tiny cohere_v2 preserves requested language");
    check(!t1.words.empty(), "tiny cohere_v2 produces word timestamps");
    for (size_t i = 0; i < t1.words.size(); ++i) {
        check(t1.words[i].end_ms >= t1.words[i].start_ms, "word end_ms >= start_ms");
        if (i > 0) check(t1.words[i].start_ms >= t1.words[i - 1].end_ms, "word timestamps are monotonic");
    }

    // Determinism across 1 vs 4 threads
    AudioRunOptions o4 = o1;
    o4.n_threads = 4;
    const AudioTranscript t4 = model->transcribe(pcm.data(), pcm.size(), o4);
    check(t1.text == t4.text, "1 vs 4 threads produce identical transcript");
    check(t1.words.size() == t4.words.size(), "1 vs 4 threads produce identical word count");
    for (size_t i = 0; i < std::min(t1.words.size(), t4.words.size()); ++i) {
        check(t1.words[i].text == t4.words[i].text && t1.words[i].start_ms == t4.words[i].start_ms &&
                  t1.words[i].end_ms == t4.words[i].end_ms,
              "1 vs 4 threads produce bit-identical word timestamps");
    }

    test_mixed_quant_cross_kv(pcm, o1, t1);
    if (const auto* cm = dynamic_cast<const cohere_v2::CohereV2Model*>(model.get())) {
        test_timestamp_overflow_guards(*cm, pcm);
    }

    // Long clip (> max_audio_clip_s = 2.0 s) exercising chunking + stitching
    std::vector<float> long_pcm(size_t{3} * 16000 + 8000, 0.0f);
    for (size_t i = 0; i < long_pcm.size(); ++i) {
        long_pcm[i] = 0.2f * std::sin(2.0f * 3.14159265f * 260.0f * static_cast<float>(i) / 16000.0f);
    }
    const AudioTranscript t_long1 = model->transcribe(long_pcm.data(), long_pcm.size(), o1);
    const AudioTranscript t_long4 = model->transcribe(long_pcm.data(), long_pcm.size(), o4);
    check(!t_long1.text.empty(), "long clip produces non-empty stitched transcript");
    check(t_long1.text == t_long4.text, "long clip is deterministic across 1 vs 4 threads");

    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);

    if (g_failures > 0) {
        std::fprintf(stderr, "test_cohere_mini: %d failures\n", g_failures);
        return 1;
    }
    std::printf("test_cohere_mini: OK\n");
    return 0;
}
