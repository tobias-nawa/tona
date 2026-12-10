// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Audio backend interface and dynamic loader for pinned libtranscribe (transcribe.cpp v0.6.0).
#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "media/audio/transcribe_abi.h"
#include "media/audio/types.h"

namespace tona::audio {

// Abstract speech-to-text and diarization backend so unit tests can inject deterministic mocks.
class AudioBackend {
public:
    virtual ~AudioBackend() = default;
    virtual AudioResult<TranscriptionResult> transcribe(const std::vector<float>& pcm16k,
                                                        const TranscribeRequest& req) = 0;
    virtual AudioResult<std::vector<SpeakerSpan>> diarize(const std::vector<float>& pcm16k, int max_speakers) = 0;
};

// Dynamically loaded libtranscribe shared library (dlopen on POSIX, LoadLibraryA on Windows).
class TranscribeLibrary {
public:
    TranscribeLibrary() = default;
    ~TranscribeLibrary();
    TranscribeLibrary(const TranscribeLibrary&) = delete;
    TranscribeLibrary& operator=(const TranscribeLibrary&) = delete;

    // Loads libtranscribe from explicit path or default search locations
    // (TONA_TRANSCRIBE_LIB, binary-adjacent, then work/transcribe/).
    AudioError load(const std::string& explicit_path = {});
    bool loaded() const { return handle_ != nullptr; }
    bool has_diarize_api() const { return has_diarize_api_; }
    std::string version() const;
    std::string library_path() const { return path_; }

    const abi::FnStatusString& status_string_fn() const { return status_string_; }

    abi::FnModelLoadParamsInit model_load_params_init = nullptr;
    abi::FnSessionParamsInit session_params_init = nullptr;
    abi::FnRunParamsInit run_params_init = nullptr;
    abi::FnSegmentInit segment_init = nullptr;
    abi::FnWordInit word_init = nullptr;
    abi::FnSpeakerSegmentInit speaker_segment_init = nullptr;
    abi::FnModelLoadFile model_load_file = nullptr;
    abi::FnModelFree model_free = nullptr;
    abi::FnSessionInit session_init = nullptr;
    abi::FnSessionFree session_free = nullptr;
    abi::FnRun run = nullptr;
    abi::FnFullText full_text = nullptr;
    abi::FnDetectedLanguage detected_language = nullptr;
    abi::FnCount n_segments = nullptr;
    abi::FnCount n_words = nullptr;
    abi::FnCount n_speaker_segments = nullptr;
    abi::FnGetSegment get_segment = nullptr;
    abi::FnGetWord get_word = nullptr;
    abi::FnGetSpeakerSegment get_speaker_segment = nullptr;

    // Standalone diarization API (include/transcribe/diarize.h, v0.6.0+)
    abi::FnDiarizeSessionParamsInit diarize_session_params_init = nullptr;
    abi::FnDiarizeParamsInit diarize_params_init = nullptr;
    abi::FnDiarizeSessionInit diarize_session_init = nullptr;
    abi::FnDiarizeSessionFree diarize_session_free = nullptr;
    abi::FnDiarizeRun diarize_run = nullptr;
    abi::FnDiarizeNSegments diarize_n_segments = nullptr;
    abi::FnDiarizeGetSegment diarize_get_segment = nullptr;

private:
    void* handle_ = nullptr;
    bool has_diarize_api_ = false;
    std::string path_;
    abi::FnVersion version_ = nullptr;
    abi::FnStatusString status_string_ = nullptr;
    abi::FnInitBackends init_backends_ = nullptr;
};

// Selects CPU by default for short audio so dictations never evict the active LLM from VRAM.
int select_transcribe_backend(size_t n_samples_16k);

// Caps ASR CPU threads to half the physical cores (overridable via TONA_AUDIO_THREADS) so dictation never starves
// foreground builds or desktop apps.
int select_asr_threads(int physical_cores);

// Searches for the libtranscribe shared library path in standard Tona locations
// (explicit path, TONA_TRANSCRIBE_LIB, binary-adjacent, then work/transcribe/).
std::string discover_transcribe_library(const std::string& explicit_path = {});

// Same discovery order as discover_transcribe_library(), with caller-supplied executable and working directories.
std::string discover_transcribe_library_in(const std::string& explicit_path, const std::string& exe_dir,
                                           const std::string& cwd);

// Creates a live AudioBackend backed by a loaded TranscribeLibrary and GGUF model files.
std::shared_ptr<AudioBackend> make_transcribe_backend(std::shared_ptr<TranscribeLibrary> lib,
                                                      std::string asr_model_path, std::string diar_model_path);

}  // namespace tona::audio
