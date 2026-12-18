// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for AudioService, model discovery, containment, and native CPU speech-to-text/diarization.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "media/audio/service.h"
#include "models/audio/registry.h"
#include "models/audio/tests/mini_nemotron_diar_fixture.h"
#include "models/audio/tests/mini_parakeet_fixture.h"
#include "testing/test_support.h"

using namespace tona::audio;
namespace fs = std::filesystem;

namespace {

std::string make_tiny_wav(size_t n_samples = 1600, uint32_t rate = 16000) {
    const uint32_t data_bytes = static_cast<uint32_t>(n_samples * 2);
    const uint32_t riff_size = 36 + data_bytes;
    std::string s;
    auto u16 = [&](uint16_t v) {
        s.push_back(static_cast<char>(v & 0xFFU));
        s.push_back(static_cast<char>((v >> 8) & 0xFFU));
    };
    auto u32 = [&](uint32_t v) {
        s.push_back(static_cast<char>(v & 0xFFU));
        s.push_back(static_cast<char>((v >> 8) & 0xFFU));
        s.push_back(static_cast<char>((v >> 16) & 0xFFU));
        s.push_back(static_cast<char>((v >> 24) & 0xFFU));
    };
    s += "RIFF";
    u32(riff_size);
    s += "WAVEfmt ";
    u32(16);
    u16(1);
    u16(1);
    u32(rate);
    u32(rate * 2);
    u16(2);
    u16(16);
    s += "data";
    u32(data_bytes);
    s.append(data_bytes, '\0');
    return s;
}

class MockBackend final : public AudioBackend {
public:
    bool fail_asr = false;
    bool fail_diar = false;
    size_t last_samples = 0;

    AudioResult<TranscriptionResult> transcribe(const std::vector<float>& pcm16k,
                                                const TranscribeRequest& req) override {
        last_samples = pcm16k.size();
        AudioResult<TranscriptionResult> r;
        if (fail_asr) {
            r.error = {AudioErrorKind::InferenceFailed, "mock_asr_fail", "ASR failure"};
            return r;
        }
        r.value.text = "Hello world";
        r.value.language = "en";
        // As the models do: word times only when the request asks for them
        if (req.word_timestamps) r.value.words = {{"Hello", 0, 400, ""}, {"world", 500, 900, ""}};
        return r;
    }

    AudioResult<std::vector<SpeakerSpan>> diarize(const std::vector<float>& /*pcm16k*/, int /*max_speakers*/) override {
        AudioResult<std::vector<SpeakerSpan>> r;
        if (fail_diar) {
            r.error = {AudioErrorKind::InferenceFailed, "mock_diar_fail", "Diarization failure"};
            return r;
        }
        r.value = {{1, 0, 450, 0.9f}, {2, 460, 950, 0.9f}};
        return r;
    }
};

void test_service_with_mock_backend() {
    auto mock = std::make_shared<MockBackend>();
    AudioService svc(mock);
    const std::string wav = make_tiny_wav(4800, 48000);  // 100 ms at 48 kHz -> 1600 samples at 16 kHz

    TranscribeRequest req;
    req.diarize = true;
    req.max_speakers = 2;
    const auto ok = svc.transcribe_bytes(wav, "clip.wav", req);
    EXPECT(ok.ok());
    EXPECT(mock->last_samples == 1600);
    EXPECT(ok.value.segments.size() == 2);
    EXPECT(ok.value.segments[0].speaker == "SPEAKER_00" && ok.value.segments[0].text == "Hello");
    EXPECT(ok.value.segments[1].speaker == "SPEAKER_01" && ok.value.segments[1].text == "world");

    mock->fail_diar = true;
    const auto d_fail = svc.transcribe_bytes(wav, "clip.wav", req);
    EXPECT(!d_fail.ok() && d_fail.error.code == "mock_diar_fail");

    mock->fail_asr = true;
    const auto a_fail = svc.transcribe_bytes(wav, "clip.wav", req);
    EXPECT(!a_fail.ok() && a_fail.error.code == "mock_asr_fail");
}

void test_model_id_validation_and_containment() {
    EXPECT(is_valid_audio_model_id("parakeet-ultra"));
    EXPECT(is_valid_audio_model_id("nemotron-3-diarization"));
    EXPECT(is_valid_audio_model_id("a"));
    EXPECT(is_valid_audio_model_id("Model_1.2-beta"));
    EXPECT(!is_valid_audio_model_id(""));
    EXPECT(!is_valid_audio_model_id("/etc/passwd"));
    EXPECT(!is_valid_audio_model_id("../foo"));
    EXPECT(!is_valid_audio_model_id("foo..bar"));
    EXPECT(!is_valid_audio_model_id(".hidden"));
    EXPECT(!is_valid_audio_model_id("foo/bar"));
    EXPECT(!is_valid_audio_model_id("C:\\Windows\\win.ini"));
    EXPECT(!is_valid_audio_model_id(std::string(65, 'a')));

    const tona::test::TempDir tmp("audio-contain");
    const fs::path models_root = tmp.path() / "models";
    const fs::path outside = tmp.path() / "outside.gguf";
    fs::create_directories(models_root / "parakeet-ultra");
    std::ofstream(outside) << "secret";
    // Direct local file path must never resolve through resolve_audio_model_path
    EXPECT(resolve_audio_model_path(outside.string(), models_root.string()).empty());
    EXPECT(resolve_audio_model_path("/etc/passwd", models_root.string()).empty());
    EXPECT(resolve_audio_model_path("../outside", models_root.string()).empty());
#ifndef _WIN32
    // Symlink escaping models_dir must be rejected by canonical containment check
    fs::create_symlink(outside, models_root / "parakeet-ultra" / "escape.gguf");
    EXPECT(resolve_audio_model_path("parakeet-ultra", models_root.string()).empty());
#endif

    // AudioService rejects traversal/path model ids with InvalidInput before loading any backend
    auto mock = std::make_shared<MockBackend>();
    AudioService svc(mock);
    TranscribeRequest bad_req;
    bad_req.model = "/etc/passwd";
    const auto r1 = svc.transcribe_bytes(make_tiny_wav(1600, 16000), "clip.wav", bad_req);
    EXPECT(!r1.ok() && r1.error.kind == AudioErrorKind::InvalidInput);
    bad_req.model = "../foo";
    const auto r2 = svc.transcribe_bytes(make_tiny_wav(1600, 16000), "clip.wav", bad_req);
    EXPECT(!r2.ok() && r2.error.kind == AudioErrorKind::InvalidInput);
}

void test_native_audio_service_path() {
    const tona::test::TempDir tmp("audio-native");
    const fs::path ok_dir = tmp.path() / "parakeet-ultra";
    const fs::path bad_dir = tmp.path() / "bad-model";
    fs::create_directories(ok_dir);
    fs::create_directories(bad_dir);
    tona::models::audio::test::write_mini_parakeet_gguf((ok_dir / "parakeet-mini.gguf").string());
    std::ofstream(bad_dir / "corrupt.gguf") << "not-a-gguf";

    EXPECT(!resolve_audio_model_path("parakeet-ultra", tmp.path().string()).empty());
    EXPECT(resolve_audio_model_path("unknown-model", tmp.path().string()).empty());

    ServiceConfig cfg;
    cfg.models_dir = tmp.path().string();
    AudioService svc(cfg);

    const std::string wav = make_tiny_wav(12800, 16000);
    TranscribeRequest req;
    req.word_timestamps = true;
    const auto ok = svc.transcribe_bytes(wav, "clip.wav", req);
    EXPECT(ok.ok());
    EXPECT(!ok.value.text.empty() && !ok.value.words.empty() && !ok.value.segments.empty());

    // Missing model returns clean ModelMissing error.
    TranscribeRequest missing_req;
    missing_req.model = "not-installed-model";
    const auto missing = svc.transcribe_bytes(wav, "clip.wav", missing_req);
    EXPECT(!missing.ok() && missing.error.kind == AudioErrorKind::ModelMissing);

    // Corrupt GGUF returns clean native_audio_load_failed error.
    TranscribeRequest bad_req;
    bad_req.model = "bad-model";
    const auto bad_res = svc.transcribe_bytes(wav, "clip.wav", bad_req);
    EXPECT(!bad_res.ok() && bad_res.error.code == "native_audio_load_failed");
}

void test_native_diarization_and_cache_eviction() {
    const tona::test::TempDir tmp("audio-native-diar");
    const fs::path ok_dir = tmp.path() / "parakeet-ultra";
    fs::create_directories(ok_dir);
    const fs::path parakeet_path = ok_dir / "parakeet-mini.gguf";
    tona::models::audio::test::write_mini_parakeet_gguf(parakeet_path.string());

    ServiceConfig cfg;
    cfg.models_dir = tmp.path().string();
    AudioService svc(cfg);
    const std::string wav = make_tiny_wav(12800, 16000);
    TranscribeRequest diar_req;
    diar_req.diarize = true;

    // Missing diarization model returns clean audio_model_missing error.
    const auto d_err = svc.transcribe_bytes(wav, "clip.wav", diar_req);
    EXPECT(!d_err.ok() && d_err.error.kind == AudioErrorKind::ModelMissing &&
           d_err.error.code == "audio_model_missing");

    // Corrupt diarization GGUF returns clean native_diarize_load_failed error.
    const fs::path bad_diar = tmp.path() / "corrupt-diar.gguf";
    std::ofstream(bad_diar) << "not-a-gguf";
    ServiceConfig bad_diar_cfg = cfg;
    bad_diar_cfg.diarization_model_path = bad_diar.string();
    AudioService bad_diar_svc(bad_diar_cfg);
    const auto bd_res = bad_diar_svc.transcribe_bytes(wav, "clip.wav", diar_req);
    EXPECT(!bd_res.ok() && bd_res.error.code == "native_diarize_load_failed");

    // Wrong-role model in diarization slot returns clean native_diarize_failed error.
    ServiceConfig wrong_role_cfg = cfg;
    wrong_role_cfg.diarization_model_path = parakeet_path.string();
    AudioService wrong_role_svc(wrong_role_cfg);
    const auto wr_res = wrong_role_svc.transcribe_bytes(wav, "clip.wav", diar_req);
    EXPECT(!wr_res.ok() && wr_res.error.code == "native_diarize_failed");

    // Valid native Parakeet + Nemotron-3-Diarization GGUF runs ASR + diarization + diarize_merge end-to-end.
    const fs::path diar_dir = tmp.path() / "audio" / "nemotron-3-diarization";
    fs::create_directories(diar_dir);
    tona::models::audio::test::write_mini_nemotron_diar_gguf((diar_dir / "nemotron-diar-mini.gguf").string());
    EXPECT(!resolve_audio_model_path("nemotron-3-diarization", tmp.path().string()).empty());
    ServiceConfig shared_cfg = cfg;
    shared_cfg.max_cached_backends = 2;
    AudioService diar_svc(shared_cfg);
    const auto d_ok = diar_svc.transcribe_bytes(wav, "clip.wav", diar_req);
    EXPECT(d_ok.ok() && !d_ok.value.segments.empty());
    EXPECT(d_ok.value.segments.front().speaker == "SPEAKER_00");
    EXPECT(diar_svc.has_diar_model() && diar_svc.diar_load_count() == 1);

    // A second distinct ASR model reuses the single shared diar_model_ without reloading it.
    fs::create_directories(tmp.path() / "parakeet-alt");
    fs::copy_file(parakeet_path, tmp.path() / "parakeet-alt" / "m.gguf");
    TranscribeRequest alt_diar_req = diar_req;
    alt_diar_req.model = "parakeet-alt";
    EXPECT(diar_svc.transcribe_bytes(wav, "clip.wav", alt_diar_req).ok());
    EXPECT(diar_svc.cached_backend_count() == 2 && diar_svc.diar_load_count() == 1);

    // Idle eviction releases cached ASR models and the shared diarizer cleanly.
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    EXPECT(diar_svc.evict_idle(std::chrono::milliseconds(5)) == 3);
    EXPECT(diar_svc.cached_backend_count() == 0 && !diar_svc.has_diar_model());
}

void test_cache_cap_and_unload_all() {
    // RAM-scaled cache cap formula (Rule 9): 1 on <= 16 GB, scaling up to 4 on 64+ GB.
    constexpr uint64_t kGiB = 1ULL << 30;
    EXPECT(max_cached_audio_backends_for_ram(0) == 1);
    EXPECT(max_cached_audio_backends_for_ram(8 * kGiB) == 1);
    EXPECT(max_cached_audio_backends_for_ram(16 * kGiB) == 1);
    EXPECT(max_cached_audio_backends_for_ram(32 * kGiB) == 2);
    EXPECT(max_cached_audio_backends_for_ram(48 * kGiB) == 3);
    EXPECT(max_cached_audio_backends_for_ram(64 * kGiB) == 4);
    EXPECT(max_cached_audio_backends_for_ram(128 * kGiB) == 4);
    EXPECT(default_max_cached_audio_backends() >= 1 && default_max_cached_audio_backends() <= 4);

    const tona::test::TempDir tmp("audio-cache-evict");
    const fs::path parakeet_path = tmp.path() / "base.gguf";
    tona::models::audio::test::write_mini_parakeet_gguf(parakeet_path.string());
    ServiceConfig cfg;
    cfg.models_dir = tmp.path().string();
    AudioService svc(cfg);
    const std::string wav = make_tiny_wav(12800, 16000);

    // Loading more than max_cached_backends distinct valid models evicts old entries cleanly.
    const size_t cap = svc.max_cached_backends();
    for (size_t i = 0; i < cap + 3; i++) {
        const std::string mid = "model-" + std::to_string(i);
        fs::create_directories(tmp.path() / mid);
        fs::copy_file(parakeet_path, tmp.path() / mid / "m.gguf");
        TranscribeRequest mreq;
        mreq.model = mid;
        EXPECT(svc.transcribe_bytes(wav, "clip.wav", mreq).ok());
        EXPECT(svc.cached_backend_count() <= cap);
    }
    EXPECT(svc.cached_backend_count() > 0);
    svc.unload_all();
    EXPECT(svc.cached_backend_count() == 0);
}

struct Gate {
    std::mutex mu;
    std::condition_variable cv;
    bool entered = false;
    bool open = false;

    void wait_enter() {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return entered; });
    }
    void enter_and_block() {
        std::unique_lock lk(mu);
        entered = true;
        cv.notify_all();
        cv.wait(lk, [&] { return open; });
    }
    void release() {
        {
            std::lock_guard lk(mu);
            open = true;
        }
        cv.notify_all();
    }
};

class BlockingAudioModel final : public tona::models::audio::AudioModel {
public:
    BlockingAudioModel(tona::models::audio::AudioRole role, Gate* gate) : role_(role), gate_(gate) {}
    std::string architecture() const override { return "mock"; }
    std::string backend() const override { return "cpu"; }
    tona::models::audio::AudioRole role() const override { return role_; }

    tona::models::audio::AudioTranscript transcribe(const float*, size_t,
                                                    const tona::models::audio::AudioRunOptions&) override {
        if (gate_) gate_->enter_and_block();
        tona::models::audio::AudioTranscript tr;
        tr.text = "hello";
        tr.language = "en";
        tr.words = {{"hello", 0, 400}};
        return tr;
    }

    std::vector<tona::models::audio::AudioSpeakerSpan> diarize(const float*, size_t,
                                                               const tona::models::audio::AudioRunOptions&) override {
        if (gate_) gate_->enter_and_block();
        return {{1, 0, 400, 0.9f}};
    }

private:
    tona::models::audio::AudioRole role_;
    Gate* gate_;
};

void test_in_use_not_evicted_and_last_used_refreshed() {
    const tona::test::TempDir tmp("audio-inuse-evict");
    const fs::path asr_file = tmp.path() / "parakeet-ultra" / "m.gguf";
    const fs::path diar_file = tmp.path() / "audio" / "nemotron-3-diarization" / "d.gguf";
    fs::create_directories(asr_file.parent_path());
    fs::create_directories(diar_file.parent_path());
    std::ofstream(asr_file) << "stub";
    std::ofstream(diar_file) << "stub";

    Gate asr_gate;
    Gate diar_gate;
    ServiceConfig cfg;
    cfg.models_dir = tmp.path().string();
    AudioService svc(cfg);
    // A manual clock: time moves only when the test advances it, so no scheduling delay can age a backend.
    const auto epoch = std::chrono::steady_clock::now();
    std::atomic<int64_t> clock_ms{0};
    svc.set_clock_for_test([&] { return epoch + std::chrono::milliseconds(clock_ms.load()); });
    svc.set_model_loader_for_test([&](const std::string& path) -> std::unique_ptr<tona::models::audio::AudioModel> {
        if (path.contains("nemotron"))
            return std::make_unique<BlockingAudioModel>(tona::models::audio::AudioRole::Diarization, &diar_gate);
        return std::make_unique<BlockingAudioModel>(tona::models::audio::AudioRole::Asr, &asr_gate);
    });

    const std::string wav = make_tiny_wav(1600, 16000);
    TranscribeRequest req;
    req.diarize = true;
    AudioResult<TranscriptionResult> result;
    std::thread worker([&] { result = svc.transcribe_bytes(wav, "clip.wav", req); });

    // ASR was taken at t=0 and is held past the idle window: evict_idle must NOT evict it while in use.
    asr_gate.wait_enter();
    clock_ms += 100;
    EXPECT(svc.evict_idle(std::chrono::milliseconds(20)) == 0);
    EXPECT(svc.cached_backend_count() == 1);
    asr_gate.release();

    // At t=100 ASR's release refreshed its last_used and the diarizer took its in-use lease, so nothing is idle.
    diar_gate.wait_enter();
    EXPECT(svc.evict_idle(std::chrono::milliseconds(60)) == 0);
    EXPECT(svc.cached_backend_count() == 1);
    clock_ms += 100;
    // Both last uses are now 100 ms old: idle ASR is evicted, the in-use diarizer MUST stay loaded.
    EXPECT(svc.evict_idle(std::chrono::milliseconds(20)) == 1);
    EXPECT(svc.cached_backend_count() == 0 && svc.has_diar_model());
    diar_gate.release();

    worker.join();
    EXPECT(result.ok() && result.value.text == "hello");
    // Diarizer completion at t=200 refreshed diar_last_used_: one millisecond short of the window it stays loaded.
    EXPECT(svc.evict_idle(std::chrono::milliseconds(60)) == 0);
    clock_ms += 59;
    EXPECT(svc.evict_idle(std::chrono::milliseconds(60)) == 0);
    EXPECT(svc.has_diar_model());
    // Idle for the full window, eviction succeeds cleanly.
    clock_ms += 1;
    EXPECT(svc.evict_idle(std::chrono::milliseconds(60)) == 1);
    EXPECT(!svc.has_diar_model());
}

void test_default_model_fallback_to_cohere() {
    const tona::test::TempDir tmp("audio-fallback");
    const fs::path cohere_dir = tmp.path() / "cohere-transcribe-2.0";
    fs::create_directories(cohere_dir);
    tona::models::audio::test::write_mini_parakeet_gguf((cohere_dir / "cohere-mini.gguf").string());

    std::string resolved_id;
    const std::string resolved_path = resolve_default_audio_model("parakeet-ultra", tmp.path().string(), &resolved_id);
    EXPECT(!resolved_path.empty() && resolved_id == "cohere-transcribe-2.0");

    int loads = 0;
    ServiceConfig cfg;
    cfg.models_dir = tmp.path().string();
    AudioService svc(cfg);
    svc.set_model_loader_for_test([&](const std::string& path) -> std::unique_ptr<tona::models::audio::AudioModel> {
        loads++;
        return tona::models::audio::load_cpu_model(path);
    });

    const std::string wav = make_tiny_wav(12800, 16000);
    // Omitted model falls back to installed cohere-transcribe-2.0 and caches it.
    const auto r1 = svc.transcribe_bytes(wav, "clip.wav", TranscribeRequest{});
    EXPECT(r1.ok() && !r1.value.text.empty());
    EXPECT(loads == 1 && svc.cached_backend_count() == 1);
    // Explicit default model name also reuses the cached fallback instead of reloading.
    TranscribeRequest def_req;
    def_req.model = "parakeet-ultra";
    const auto r2 = svc.transcribe_bytes(wav, "clip.wav", def_req);
    EXPECT(r2.ok() && loads == 1);
    // Explicit non-default missing model still fails with ModelMissing.
    TranscribeRequest bad_req;
    bad_req.model = "other-missing-model";
    const auto r3 = svc.transcribe_bytes(wav, "clip.wav", bad_req);
    EXPECT(!r3.ok() && r3.error.kind == AudioErrorKind::ModelMissing);
}

}  // namespace

int main() {
    return tona::test::run("test_audio_service", [] {
        test_service_with_mock_backend();
        test_model_id_validation_and_containment();
        test_native_audio_service_path();
        test_native_diarization_and_cache_eviction();
        test_cache_cap_and_unload_all();
        test_in_use_not_evicted_and_last_used_refreshed();
        test_default_model_fallback_to_cohere();
    });
}
