// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for AudioService, model discovery, CPU-default backend policy, and dynamic libtranscribe loading.
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "media/audio/service.h"
#include "testing/test_support.h"

using namespace tona::audio;
namespace fs = std::filesystem;

namespace {

std::string g_fake_lib;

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
                                                const TranscribeRequest& /*req*/) override {
        last_samples = pcm16k.size();
        AudioResult<TranscriptionResult> r;
        if (fail_asr) {
            r.error = {AudioErrorKind::InferenceFailed, "mock_asr_fail", "ASR failure"};
            return r;
        }
        r.value.text = "Hello world";
        r.value.language = "en";
        r.value.words = {{"Hello", 0, 400, ""}, {"world", 500, 900, ""}};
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

void test_backend_policy_and_discovery() {
    EXPECT(select_transcribe_backend(16000ULL * 30) == abi::kBackendCpu);
    EXPECT(select_transcribe_backend(16000ULL * (kCpuDefaultMaxSeconds + 10)) == abi::kBackendAuto);
#ifndef _WIN32
    setenv("TONA_AUDIO_BACKEND", "auto", 1);
    EXPECT(select_transcribe_backend(16000ULL * 10) == abi::kBackendAuto);
    setenv("TONA_AUDIO_BACKEND", "cpu", 1);
    EXPECT(select_transcribe_backend(16000ULL * 3600) == abi::kBackendCpu);
    unsetenv("TONA_AUDIO_BACKEND");
#endif

    TranscribeLibrary missing;
    const AudioError err = missing.load("/nonexistent/libtranscribe.so");
    EXPECT(!err.ok() && err.kind == AudioErrorKind::RuntimeMissing);
    EXPECT(err.code == "audio_runtime_missing");

    const AudioError empty_err = missing.load("");
    EXPECT(!empty_err.ok() && empty_err.kind == AudioErrorKind::RuntimeMissing);
    EXPECT(missing.version().empty());
#ifndef _WIN32
    setenv("TONA_TRANSCRIBE_LIB", "/custom/libtranscribe.so", 1);
    EXPECT(discover_transcribe_library() == "/custom/libtranscribe.so");
    unsetenv("TONA_TRANSCRIBE_LIB");
    // A valid shared library that does not export transcribe.cpp symbols must fail cleanly
    TranscribeLibrary wrong_abi;
    const AudioError abi_err = wrong_abi.load("libc.so.6");
    EXPECT(!abi_err.ok() && abi_err.kind == AudioErrorKind::RuntimeMissing);
#endif
}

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

void test_dynamic_library_and_model_resolution() {
    if (g_fake_lib.empty()) return;
    const tona::test::TempDir tmp("audio-dyn");
    const fs::path asr_dir = tmp.path() / "parakeet-ultra";
    const fs::path diar_dir = tmp.path() / "audio" / "nemotron-3-diarization";
    fs::create_directories(asr_dir);
    fs::create_directories(diar_dir);
    {
        std::ofstream(asr_dir / "parakeet-ultra-q8_0.gguf") << "stub";
        std::ofstream(diar_dir / "nemotron-3-diarization-q8_0.gguf") << "stub";
    }
    EXPECT(!resolve_audio_model_path("parakeet-ultra", tmp.path().string()).empty());
    EXPECT(!resolve_audio_model_path("nemotron-3-diarization", tmp.path().string()).empty());
    EXPECT(resolve_audio_model_path("unknown-model", tmp.path().string()).empty());

    TranscribeLibrary direct_lib;
    EXPECT(direct_lib.load(g_fake_lib).ok());
    EXPECT(direct_lib.loaded() && direct_lib.version() == "0.5.2-fake");

    ServiceConfig cfg;
    cfg.library_path = g_fake_lib;
    cfg.models_dir = tmp.path().string();
    AudioService live(cfg);

    TranscribeRequest req;
    req.diarize = true;
    const auto res = live.transcribe_bytes(make_tiny_wav(1600, 16000), "clip.wav", req);
    EXPECT(res.ok());
    EXPECT(res.value.text == "Hello from fake lib");
    EXPECT(res.value.language == "en");
    EXPECT(res.value.segments.size() == 2);
    EXPECT(res.value.segments[0].speaker == "SPEAKER_00");
    EXPECT(res.value.segments[1].speaker == "SPEAKER_01");

    // Missing model returns audio_runtime_missing
    TranscribeRequest missing_req;
    missing_req.model = "not-installed-model";
    const auto missing = live.transcribe_bytes(make_tiny_wav(1600, 16000), "clip.wav", missing_req);
    EXPECT(!missing.ok() && missing.error.kind == AudioErrorKind::ModelMissing);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) g_fake_lib = argv[1];
    return tona::test::run("test_audio_service", [] {
        test_backend_policy_and_discovery();
        test_service_with_mock_backend();
        test_dynamic_library_and_model_resolution();
    });
}
