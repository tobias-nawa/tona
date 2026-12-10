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
#include "models/audio/tests/mini_nemotron_diar_fixture.h"
#include "models/audio/tests/mini_parakeet_fixture.h"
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
    EXPECT(select_asr_threads(16) == 8 && select_asr_threads(6) == 3 && select_asr_threads(1) == 1);
#ifndef _WIN32
    setenv("TONA_AUDIO_THREADS", "5", 1);
    EXPECT(select_asr_threads(16) == 5);
    setenv("TONA_AUDIO_THREADS", "0", 1);
    EXPECT(select_asr_threads(16) == 8);
    unsetenv("TONA_AUDIO_THREADS");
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
    EXPECT(!err.message.contains("scripts/transcribe.sh"));

    const AudioError empty_err = missing.load("");
    EXPECT(!empty_err.ok() && empty_err.kind == AudioErrorKind::RuntimeMissing);
    EXPECT(!empty_err.message.contains("scripts/transcribe.sh"));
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

void test_binary_adjacent_discovery() {
#ifdef _WIN32
    constexpr const char* kLibName = "transcribe.dll";
#elif defined(__APPLE__)
    constexpr const char* kLibName = "libtranscribe.dylib";
#else
    constexpr const char* kLibName = "libtranscribe.so";
#endif
    const tona::test::TempDir tmp("audio-discover");
    const fs::path exe_dir = tmp.path() / "release" / "bin";
    const fs::path cwd = tmp.path() / "repo";
    const fs::path dev_dir = cwd / "work" / "transcribe" / "v0.6.0" / "bundle";
    fs::create_directories(exe_dir);
    fs::create_directories(dev_dir);
    const fs::path dev_lib = dev_dir / kLibName;
    std::ofstream(dev_lib) << "dev-stub";

    // Without binary-adjacent library, discovery falls back to work/transcribe/.
    EXPECT(discover_transcribe_library_in("", exe_dir.string(), cwd.string()) == dev_lib.string());

    // Once placed next to the executable, binary-adjacent wins over work/transcribe/.
    const fs::path adj_lib = exe_dir / kLibName;
    if (!g_fake_lib.empty()) {
        fs::copy_file(g_fake_lib, adj_lib, fs::copy_options::overwrite_existing);
    } else {
        std::ofstream(adj_lib) << "adjacent-stub";
    }
    const std::string found = discover_transcribe_library_in("", exe_dir.string(), cwd.string());
    EXPECT(found == adj_lib.string());

    // Explicit path overrides binary-adjacent discovery.
    EXPECT(discover_transcribe_library_in("/explicit/libtranscribe.so", exe_dir.string(), cwd.string()) ==
           "/explicit/libtranscribe.so");
#ifndef _WIN32
    // TONA_TRANSCRIBE_LIB overrides binary-adjacent discovery, while explicit path still wins over env.
    setenv("TONA_TRANSCRIBE_LIB", "/env/libtranscribe.so", 1);
    EXPECT(discover_transcribe_library_in("", exe_dir.string(), cwd.string()) == "/env/libtranscribe.so");
    EXPECT(discover_transcribe_library_in("/explicit/libtranscribe.so", exe_dir.string(), cwd.string()) ==
           "/explicit/libtranscribe.so");
    unsetenv("TONA_TRANSCRIBE_LIB");
#endif
    if (!g_fake_lib.empty()) {
        TranscribeLibrary loaded;
        EXPECT(loaded.load(found).ok());
        EXPECT(loaded.library_path() == adj_lib.string());
    }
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
    EXPECT(direct_lib.loaded());
    EXPECT(direct_lib.has_diarize_api());
    EXPECT(direct_lib.version() == "0.6.0-fake");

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

    // Loading more than kMaxCachedAudioBackends distinct valid models evicts old entries cleanly
    for (size_t i = 0; i < kMaxCachedAudioBackends + 2; i++) {
        const std::string mid = "model-" + std::to_string(i);
        fs::create_directories(tmp.path() / mid);
        std::ofstream(tmp.path() / mid / "m.gguf") << "stub";
        TranscribeRequest mreq;
        mreq.model = mid;
        EXPECT(live.transcribe_bytes(make_tiny_wav(1600, 16000), "clip.wav", mreq).ok());
    }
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

void test_diarize_and_loader_error_paths() {
    if (g_fake_lib.empty()) return;
    const tona::test::TempDir tmp("audio-err");
    auto lib = std::make_shared<TranscribeLibrary>();
    EXPECT(lib->load(g_fake_lib).ok());

    const fs::path ok_asr = tmp.path() / "ok-asr.gguf";
    const fs::path bad_load = tmp.path() / "fail-load.gguf";
    const fs::path bad_sess = tmp.path() / "fail-session.gguf";
    const fs::path bad_run = tmp.path() / "fail-run.gguf";
    const fs::path bad_diar_sess = tmp.path() / "fail-diar-session.gguf";
    const fs::path bad_diar_run = tmp.path() / "fail-diar-run.gguf";
    for (const auto& p : {ok_asr, bad_load, bad_sess, bad_run, bad_diar_sess, bad_diar_run}) std::ofstream(p) << "stub";

    const std::vector<float> pcm(1600, 0.0f);
    const TranscribeRequest req;

    // Missing diarization model fails cleanly on diarize() while transcribe() still works
    auto no_diar = make_transcribe_backend(lib, ok_asr.string(), "");
    EXPECT(no_diar->transcribe(pcm, req).ok());
    const auto md = no_diar->diarize(pcm, 2);
    EXPECT(!md.ok() && md.error.kind == AudioErrorKind::ModelMissing);

    // ASR load/session/run errors
    EXPECT(make_transcribe_backend(lib, bad_load.string(), "")->transcribe(pcm, req).error.code ==
           "audio_model_load_failed");
    EXPECT(make_transcribe_backend(lib, bad_sess.string(), "")->transcribe(pcm, req).error.code ==
           "audio_session_failed");
    EXPECT(make_transcribe_backend(lib, bad_run.string(), "")->transcribe(pcm, req).error.code ==
           "audio_inference_failed");

    // Diarization session/run errors via v0.6.0 diarize.h API
    EXPECT(make_transcribe_backend(lib, ok_asr.string(), bad_diar_sess.string())->diarize(pcm, 2).error.code ==
           "audio_diarization_failed");
    EXPECT(make_transcribe_backend(lib, ok_asr.string(), bad_diar_run.string())->diarize(pcm, 2).error.code ==
           "audio_diarization_failed");
}

void test_native_audio_service_path() {
#ifndef _WIN32
    const tona::test::TempDir tmp("audio-native");
    const fs::path ok_dir = tmp.path() / "parakeet-ultra";
    const fs::path bad_dir = tmp.path() / "bad-model";
    fs::create_directories(ok_dir);
    fs::create_directories(bad_dir);
    tona::models::audio::test::write_mini_parakeet_gguf((ok_dir / "parakeet-mini.gguf").string());
    std::ofstream(bad_dir / "corrupt.gguf") << "not-a-gguf";

    setenv("TONA_AUDIO_NATIVE", "1", 1);
    ServiceConfig cfg;
    cfg.models_dir = tmp.path().string();
    AudioService svc(cfg);

    const std::string wav = make_tiny_wav(12800, 16000);
    TranscribeRequest req;
    req.word_timestamps = true;
    const auto ok = svc.transcribe_bytes(wav, "clip.wav", req);
    EXPECT(ok.ok());
    EXPECT(!ok.value.text.empty() && !ok.value.words.empty() && !ok.value.segments.empty());

    // Missing diarization model returns clean audio_model_missing error in native path.
    TranscribeRequest diar_req;
    diar_req.diarize = true;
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
    wrong_role_cfg.diarization_model_path = (ok_dir / "parakeet-mini.gguf").string();
    AudioService wrong_role_svc(wrong_role_cfg);
    const auto wr_res = wrong_role_svc.transcribe_bytes(wav, "clip.wav", diar_req);
    EXPECT(!wr_res.ok() && wr_res.error.code == "native_diarize_failed");

    // Valid native Parakeet + Nemotron-3-Diarization GGUF runs ASR + diarization + diarize_merge end-to-end.
    const fs::path diar_dir = tmp.path() / "audio" / "nemotron-3-diarization";
    fs::create_directories(diar_dir);
    tona::models::audio::test::write_mini_nemotron_diar_gguf((diar_dir / "nemotron-diar-mini.gguf").string());
    AudioService diar_svc(cfg);
    const auto d_ok = diar_svc.transcribe_bytes(wav, "clip.wav", diar_req);
    EXPECT(d_ok.ok() && !d_ok.value.segments.empty());
    EXPECT(d_ok.value.segments.front().speaker == "SPEAKER_00");

    // Corrupt GGUF returns clean native_audio_load_failed error.
    TranscribeRequest bad_req;
    bad_req.model = "bad-model";
    const auto bad_res = svc.transcribe_bytes(wav, "clip.wav", bad_req);
    EXPECT(!bad_res.ok() && bad_res.error.code == "native_audio_load_failed");

    unsetenv("TONA_AUDIO_NATIVE");
#endif
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) g_fake_lib = argv[1];
    return tona::test::run("test_audio_service", [] {
        test_backend_policy_and_discovery();
        test_binary_adjacent_discovery();
        test_service_with_mock_backend();
        test_dynamic_library_and_model_resolution();
        test_model_id_validation_and_containment();
        test_diarize_and_loader_error_paths();
        test_native_audio_service_path();
    });
}
