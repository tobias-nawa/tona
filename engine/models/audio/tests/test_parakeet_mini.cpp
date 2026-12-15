// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Synthetic mini Parakeet end-to-end test: GGUF load, subsampler, FastConformer, built-in VAD head and long-form
// pause-guided segmenter, TDT decode, registry hooks, and 1 vs 4 thread determinism.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf/gguf.h"
#include "models/audio/parakeet/model.h"
#include "models/audio/parakeet/tdt_decode.h"
#include "models/audio/parakeet/vad.h"
#include "models/audio/registry.h"
#include "models/audio/tests/mini_parakeet_fixture.h"

namespace {

using namespace tona;
using namespace tona::models::audio;
using namespace tona::models::audio::parakeet;
using namespace tona::models::audio::test;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

class StubAudioModel final : public AudioModel {
public:
    std::string architecture() const override { return "stub"; }
    std::string backend() const override { return "cpu"; }
    AudioRole role() const override { return AudioRole::Asr; }
};

std::vector<float> make_sine_pcm(size_t n_samples) {
    std::vector<float> pcm(n_samples);
    for (size_t i = 0; i < n_samples; ++i) {
        pcm[i] = 0.25f * std::sin(static_cast<float>(i) * 0.1f);
    }
    return pcm;
}

void test_registry_and_defaults() {
    // Base AudioModel defaults throw cleanly when unimplemented.
    StubAudioModel stub;
    bool threw_tr = false;
    try {
        (void)stub.transcribe(nullptr, 0, {});
    } catch (const std::runtime_error&) {
        threw_tr = true;
    }
    bool threw_diar = false;
    try {
        (void)stub.diarize(nullptr, 0, {});
    } catch (const std::runtime_error&) {
        threw_diar = true;
    }
    check(threw_tr && threw_diar, "AudioModel default transcribe/diarize throw");

    // Unknown architecture GGUF throws cleanly in load_cpu_model.
    const std::string bad_path = (std::filesystem::temp_directory_path() / "tona_unknown_arch.gguf").string();
    MiniGgufBuilder bad;
    bad.kv_str("general.architecture", "unknown_audio_arch");
    bad.write(bad_path);
    bool threw_arch = false;
    try {
        (void)load_cpu_model(bad_path);
    } catch (const std::runtime_error&) {
        threw_arch = true;
    }
    std::error_code ec;
    std::filesystem::remove(bad_path, ec);
    check(threw_arch, "load_cpu_model throws on unsupported architecture");

    // Thread resolver and deterministic flag.
    check(resolve_audio_threads(3) == 3, "resolve_audio_threads explicit override");
    check(resolve_audio_threads(0) >= 1, "resolve_audio_threads default >= 1");
    AudioRunOptions det_opts;
    det_opts.deterministic = true;
    check(is_deterministic(det_opts), "is_deterministic honors opts.deterministic");
}

void test_parakeet_end_to_end_and_determinism() {
    const std::string path = (std::filesystem::temp_directory_path() / "tona_parakeet_mini.gguf").string();
    write_mini_parakeet_gguf(path);

    auto model = load_cpu_model(path);
    check(model && model->architecture() == "parakeet" && model->backend() == "cpu" && model->role() == AudioRole::Asr,
          "Loaded synthetic Parakeet GGUF");

    // 0.8 seconds of synthetic audio -> 80 mel frames -> 10 encoder frames.
    const std::vector<float> pcm = make_sine_pcm(12800);
    AudioRunOptions o1;
    o1.n_threads = 1;
    o1.deterministic = true;
    const AudioTranscript r1 = model->transcribe(pcm.data(), pcm.size(), o1);

    AudioRunOptions o4;
    o4.n_threads = 4;
    o4.deterministic = true;
    const AudioTranscript r4 = model->transcribe(pcm.data(), pcm.size(), o4);

    check(!r1.text.empty() && r1.words.size() == 5, "Synthetic Parakeet emits expected 5 words over 10 frames");
    check(r1.text == r4.text && r1.words.size() == r4.words.size(), "Parakeet deterministic across 1 vs 4 threads");
    for (size_t i = 0; i < r1.words.size() && i < r4.words.size(); ++i) {
        check(r1.words[i].text == r4.words[i].text && r1.words[i].start_ms == r4.words[i].start_ms &&
                  r1.words[i].end_ms == r4.words[i].end_ms,
              "Word spans identical across 1 vs 4 threads");
    }

    // Empty PCM returns empty transcript cleanly.
    const AudioTranscript empty = model->transcribe(nullptr, 0, o1);
    check(empty.text.empty() && empty.segments.empty(), "Empty PCM returns empty transcript");

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

void test_vad_and_long_form_segmenter() {
    const auto tmp = std::filesystem::temp_directory_path();
    // 1. VAD pause-run split (negative bias -> low speech prob -> contiguous silence run in choose_split_frame).
    const std::string pause_path = (tmp / "tona_parakeet_vad_pause.gguf").string();
    MiniParakeetOptions pause_opts;
    pause_opts.with_vad = true;
    pause_opts.vad_out_bias = -4.0f;
    pause_opts.max_segment_s = 1.6f;
    pause_opts.min_segment_s = 0.4f;
    pause_opts.min_pause_s = 0.16f;
    pause_opts.scan_block_s = 3.2f;
    write_mini_parakeet_gguf(pause_path, pause_opts);

    // 4.8 seconds spans multiple scan blocks and splits into >= 3 segments.
    const std::vector<float> long_pcm = make_sine_pcm(static_cast<size_t>(16000) * 5 - 3200);
    {
        auto m = std::make_unique<ParakeetModel>(std::make_unique<Gguf>(pause_path));
        const std::vector<float> fake_sub(static_cast<size_t>(10) * MiniDims::kD, 0.1f);
        const std::vector<float> probs = run_vad_head(m->hparams(), m->weights(), fake_sub.data(), 10, 2);
        check(probs.size() == 10, "run_vad_head output frame count");
        for (float p : probs) check(p > 0.0f && p < 0.5f, "Negative VAD bias produces low speech probability");

        const auto spans = segment_long_audio(m->hparams(), m->weights(), long_pcm.data(), long_pcm.size(), 2);
        check(spans.size() >= 3 && spans.front().start == 0 && spans.back().end == long_pcm.size(),
              "VAD pause-run segmenter splits long audio across scan blocks");

        // Short audio returns single full span.
        const auto short_spans = segment_long_audio(m->hparams(), m->weights(), long_pcm.data(), 16000, 1);
        check(short_spans.size() == 1 && short_spans[0].end == 16000, "Short audio skips VAD segmentation");

        // End-to-end transcribe() takes the long-form segmented path.
        AudioRunOptions opts;
        opts.n_threads = 2;
        const AudioTranscript tr = m->transcribe(long_pcm.data(), long_pcm.size(), opts);
        check(tr.segments.size() >= 3 && !tr.text.empty(), "ParakeetModel::transcribe long-form multi-segment path");
    }

    // 2. VAD fallback split (positive bias -> all frames > threshold -> minimum-probability fallback path).
    const std::string speech_path = (tmp / "tona_parakeet_vad_speech.gguf").string();
    MiniParakeetOptions speech_opts = pause_opts;
    speech_opts.vad_out_bias = 6.0f;
    write_mini_parakeet_gguf(speech_path, speech_opts);
    {
        auto m = std::make_unique<ParakeetModel>(std::make_unique<Gguf>(speech_path));
        const auto spans = segment_long_audio(m->hparams(), m->weights(), long_pcm.data(), long_pcm.size(), 1);
        check(spans.size() >= 3 && spans.back().end == long_pcm.size(),
              "VAD fallback split handles continuous speech without pauses");
    }

    // 3. No-VAD fixed-window fallback path.
    const std::string novad_path = (tmp / "tona_parakeet_novad.gguf").string();
    MiniParakeetOptions novad_opts = pause_opts;
    novad_opts.with_vad = false;
    write_mini_parakeet_gguf(novad_path, novad_opts);
    {
        auto m = std::make_unique<ParakeetModel>(std::make_unique<Gguf>(novad_path));
        const auto spans = segment_long_audio(m->hparams(), m->weights(), long_pcm.data(), long_pcm.size(), 1);
        check(spans.size() == 3 && spans.back().end == long_pcm.size(), "Fixed-window fallback when VAD absent");
    }

    std::error_code ec;
    std::filesystem::remove(pause_path, ec);
    std::filesystem::remove(speech_path, ec);
    std::filesystem::remove(novad_path, ec);
}

void test_vad_edge_duration_and_invalid_hparams() {
    const auto tmp = std::filesystem::temp_directory_path();
    // CORE-P0-2: audio lengths in [480001, 480159] (30.0001 s - 30.0099 s) previously infinite-looped when
    // max_segment_s = 30.
    const std::string vad30_path = (tmp / "tona_parakeet_vad30.gguf").string();
    MiniParakeetOptions opts;
    opts.with_vad = true;
    opts.max_segment_s = 30.0f;
    opts.min_segment_s = 1.0f;
    opts.scan_block_s = 120.0f;
    write_mini_parakeet_gguf(vad30_path, opts);
    {
        auto m = std::make_unique<ParakeetModel>(std::make_unique<Gguf>(vad30_path));
        for (size_t n_samples : {size_t{480001}, size_t{480159}}) {
            const std::vector<float> pcm(n_samples, 0.01f);
            const auto spans = segment_long_audio(m->hparams(), m->weights(), pcm.data(), pcm.size(), 1);
            check(spans.size() == 2 && spans[0].start == 0 && spans[0].end == 480000 && spans[1].start == 480000 &&
                      spans[1].end == n_samples,
                  "VAD segmenter terminates with exact spans on 30.0001-30.0099 s edge lengths");
        }
    }

    // CORE-P0-9: invalid sample_rate or blank_id rejected at GGUF load time.
    const std::string bad_sr = (tmp / "tona_parakeet_bad_sr.gguf").string();
    MiniGgufBuilder b1;
    b1.kv_str("general.architecture", "parakeet");
    b1.kv_i32("stt.frontend.sample_rate", 0);
    b1.write(bad_sr);
    bool threw_sr = false;
    try {
        (void)load_cpu_model(bad_sr);
    } catch (const std::runtime_error&) {
        threw_sr = true;
    }
    check(threw_sr, "Parakeet rejects sample_rate <= 0 at load");

    const std::string bad_blank = (tmp / "tona_parakeet_bad_blank.gguf").string();
    MiniGgufBuilder b2;
    b2.kv_str("general.architecture", "parakeet");
    b2.kv_i32("stt.parakeet.predictor.vocab", 8);
    b2.kv_i32("tokenizer.ggml.blank_token_id", 8);
    b2.write(bad_blank);
    bool threw_blank = false;
    try {
        (void)load_cpu_model(bad_blank);
    } catch (const std::runtime_error&) {
        threw_blank = true;
    }
    check(threw_blank, "Parakeet rejects out-of-range blank_id at load");

    std::error_code ec;
    std::filesystem::remove(vad30_path, ec);
    std::filesystem::remove(bad_sr, ec);
    std::filesystem::remove(bad_blank, ec);
}

void test_tdt_decode_large_duration_no_overflow() {
    const std::string path = (std::filesystem::temp_directory_path() / "tona_parakeet_tdt_dur.gguf").string();
    write_mini_parakeet_gguf(path);
    {
        auto m = std::make_unique<ParakeetModel>(std::make_unique<Gguf>(path));
        const std::vector<float> enc(static_cast<size_t>(4) * MiniDims::kD, 0.0f);
        ParakeetHparams hp = m->hparams();
        hp.durations[2] = std::numeric_limits<int>::max();
        // Non-blank with INT_MAX duration emits one token and advances cleanly in 64-bit without overflow.
        const auto emitted = run_tdt_decode(hp, m->weights(), enc.data(), 4, 1);
        check(emitted.size() == 1 && emitted[0].start_frame == 0 &&
                  emitted[0].end_frame == std::numeric_limits<int32_t>::max(),
              "run_tdt_decode handles large duration without signed 32-bit overflow");
        // Blank token with INT_MAX duration also advances in 64-bit without overflow.
        hp.blank_id = 1;
        const auto blanks = run_tdt_decode(hp, m->weights(), enc.data(), 4, 1);
        check(blanks.empty(), "run_tdt_decode blank branch advances in 64-bit without overflow");
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

void test_vad_segmenter_large_durations_no_overflow() {
    const std::string path = (std::filesystem::temp_directory_path() / "tona_parakeet_vad_ovf.gguf").string();
    write_mini_parakeet_gguf(path);
    {
        auto m = std::make_unique<ParakeetModel>(std::make_unique<Gguf>(path));
        const std::vector<float> pcm(16000, 0.01f);
        ParakeetHparams hp = m->hparams();
        hp.max_segment_s = 1e35f;
        const auto single = segment_long_audio(hp, m->weights(), pcm.data(), pcm.size(), 1);
        check(single.size() == 1 && single[0].start == 0 && single[0].end == pcm.size(),
              "segment_long_audio clamps huge max_segment_s in double without UB");

        hp.max_segment_s = 0.24f;
        hp.scan_block_s = 1e35f;
        hp.min_segment_s = 1e35f;
        hp.min_pause_s = 1e35f;
        const auto split = segment_long_audio(hp, m->weights(), pcm.data(), pcm.size(), 1);
        check(split.size() >= 2 && split.front().start == 0 && split.back().end == pcm.size(),
              "segment_long_audio clamps huge scan_block/min_segment/min_pause in VAD loop without UB");
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

}  // namespace

int main() {
    test_registry_and_defaults();
    test_parakeet_end_to_end_and_determinism();
    test_vad_and_long_form_segmenter();
    test_vad_edge_duration_and_invalid_hparams();
    test_tdt_decode_large_duration_no_overflow();
    test_vad_segmenter_large_durations_no_overflow();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_parakeet_mini: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("test_parakeet_mini: ok\n");
    return EXIT_SUCCESS;
}
