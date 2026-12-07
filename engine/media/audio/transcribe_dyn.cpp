// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/transcribe_dyn.h"

#include <algorithm>
#include <filesystem>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "base/env.h"

namespace tona::audio {

namespace fs = std::filesystem;

namespace {

#ifdef _WIN32
constexpr const char* kLibName = "transcribe.dll";
void* open_lib(const std::string& p) { return reinterpret_cast<void*>(LoadLibraryA(p.c_str())); }
void close_lib(void* h) {
    if (h) FreeLibrary(reinterpret_cast<HMODULE>(h));
}
void* sym_lib(void* h, const char* name) {
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(h), name));
}
#elif defined(__APPLE__)
constexpr const char* kLibName = "libtranscribe.dylib";
void* open_lib(const std::string& p) { return dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL); }
void close_lib(void* h) {
    if (h) dlclose(h);
}
void* sym_lib(void* h, const char* name) { return dlsym(h, name); }
#else
constexpr const char* kLibName = "libtranscribe.so";
void* open_lib(const std::string& p) { return dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL); }
void close_lib(void* h) {
    if (h) dlclose(h);
}
void* sym_lib(void* h, const char* name) { return dlsym(h, name); }
#endif

void* bind_raw(void* handle, const char* name, bool& all_ok) {
    void* ptr = sym_lib(handle, name);
    if (!ptr) all_ok = false;
    return ptr;
}

template <class Fn>
void bind_sym(void* handle, const char* name, Fn& out, bool& all_ok) {
    if (void* ptr = bind_raw(handle, name, all_ok)) out = reinterpret_cast<Fn>(ptr);
}

std::string find_under(const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return {};
    for (fs::recursive_directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec)) {
        if (it.depth() > 4) {
            it.disable_recursion_pending();
            continue;
        }
        if (it->is_regular_file(ec) && it->path().filename() == kLibName) return it->path().string();
    }
    return {};
}

struct LoadedModel {
    std::shared_ptr<TranscribeLibrary> lib;
    abi::Model* model = nullptr;
    abi::Session* session = nullptr;
    int backend = abi::kBackendCpu;

    ~LoadedModel() { reset(); }
    void reset() {
        if (session && lib && lib->session_free) lib->session_free(session);
        if (model && lib && lib->model_free) lib->model_free(model);
        session = nullptr;
        model = nullptr;
    }
};

std::string status_text(const TranscribeLibrary& lib, abi::Status st) {
    if (lib.status_string_fn()) {
        const char* s = lib.status_string_fn()(st);
        if (s && *s) return s;
    }
    return "status " + std::to_string(st);
}

AudioError ensure_loaded(LoadedModel& slot, const std::string& model_path, int backend, const char* role) {
    if (slot.model && slot.session && slot.backend == backend) return {};
    if (model_path.empty() || !fs::is_regular_file(model_path)) {
        return {AudioErrorKind::ModelMissing, "audio_model_missing",
                std::string("Audio ") + role + " model not found (" + model_path +
                    "). Install audio models via `tona setup` or set TONA_AUDIO_MODEL."};
    }
    slot.reset();
    abi::ModelLoadParams mp{};
    slot.lib->model_load_params_init(&mp);
    mp.backend = backend;
    const abi::Status mst = slot.lib->model_load_file(model_path.c_str(), &mp, &slot.model);
    if (mst != abi::kOk || !slot.model) {
        slot.reset();
        return {AudioErrorKind::InferenceFailed, "audio_model_load_failed",
                "Failed to load audio model " + model_path + ": " + status_text(*slot.lib, mst)};
    }
    abi::SessionParams sp{};
    slot.lib->session_params_init(&sp);
    const abi::Status sst = slot.lib->session_init(slot.model, &sp, &slot.session);
    if (sst != abi::kOk || !slot.session) {
        slot.reset();
        return {AudioErrorKind::InferenceFailed, "audio_session_failed",
                "Failed to initialize audio session: " + status_text(*slot.lib, sst)};
    }
    slot.backend = backend;
    return {};
}

void collect_asr_result(const TranscribeLibrary& lib, abi::Session* session, size_t n_samples,
                        TranscriptionResult& out) {
    out.duration_s = static_cast<double>(n_samples) / static_cast<double>(kTargetSampleRate);
    if (const char* txt = lib.full_text(session)) out.text = txt;
    if (const char* lang = lib.detected_language(session)) out.language = lang;

    const int n_seg = lib.n_segments(session);
    for (int i = 0; i < n_seg; i++) {
        abi::Segment s{};
        lib.segment_init(&s);
        if (lib.get_segment(session, i, &s) == abi::kOk && s.text) {
            Segment seg;
            seg.text = s.text;
            seg.start_ms = s.t0_ms;
            seg.end_ms = s.t1_ms;
            out.segments.push_back(std::move(seg));
        }
    }
    const int n_w = lib.n_words(session);
    for (int i = 0; i < n_w; i++) {
        abi::Word w{};
        lib.word_init(&w);
        if (lib.get_word(session, i, &w) == abi::kOk && w.text) {
            Word word;
            word.text = w.text;
            word.start_ms = w.t0_ms;
            word.end_ms = w.t1_ms;
            out.words.push_back(std::move(word));
        }
    }
}

class TranscribeBackend final : public AudioBackend {
public:
    TranscribeBackend(std::shared_ptr<TranscribeLibrary> lib, std::string asr_path, std::string diar_path)
        : lib_(std::move(lib)), asr_path_(std::move(asr_path)), diar_path_(std::move(diar_path)) {
        asr_.lib = lib_;
        diar_.lib = lib_;
    }

    AudioResult<TranscriptionResult> transcribe(const std::vector<float>& pcm16k,
                                                const TranscribeRequest& req) override {
        std::lock_guard lk(mu_);
        AudioResult<TranscriptionResult> res;
        const int backend = select_transcribe_backend(pcm16k.size());
        res.error = ensure_loaded(asr_, asr_path_, backend, "transcription");
        if (!res.ok()) return res;

        abi::RunParams rp{};
        lib_->run_params_init(&rp);
        rp.task = abi::kTaskTranscribe;
        rp.timestamps = (req.word_timestamps || req.diarize) ? abi::kTimestampsWord : abi::kTimestampsAuto;
        rp.diarize = abi::kDiarizeOff;
        rp.language = req.language.empty() ? nullptr : req.language.c_str();
        rp.prompt = req.prompt.empty() ? nullptr : req.prompt.c_str();

        const abi::Status st = lib_->run(asr_.session, pcm16k.data(), static_cast<int>(pcm16k.size()), &rp);
        if (st != abi::kOk) {
            res.error = {AudioErrorKind::InferenceFailed, "audio_inference_failed",
                         "Audio transcription failed: " + status_text(*lib_, st)};
            return res;
        }
        collect_asr_result(*lib_, asr_.session, pcm16k.size(), res.value);
        return res;
    }

    AudioResult<std::vector<SpeakerSpan>> diarize(const std::vector<float>& pcm16k, int /*max_speakers*/) override {
        std::lock_guard lk(mu_);
        AudioResult<std::vector<SpeakerSpan>> res;
        // Diarization (Nemotron-3-Diarization, ~109 MB) runs at 42-176x RT on CPU without touching LLM VRAM.
        res.error = ensure_loaded(diar_, diar_path_, abi::kBackendCpu, "diarization");
        if (!res.ok()) return res;

        abi::RunParams rp{};
        lib_->run_params_init(&rp);
        rp.task = abi::kTaskTranscribe;
        rp.diarize = abi::kDiarizeOn;

        const abi::Status st = lib_->run(diar_.session, pcm16k.data(), static_cast<int>(pcm16k.size()), &rp);
        if (st != abi::kOk) {
            res.error = {AudioErrorKind::InferenceFailed, "audio_diarization_failed",
                         "Speaker diarization failed: " + status_text(*lib_, st)};
            return res;
        }
        const int n = lib_->n_speaker_segments(diar_.session);
        for (int i = 0; i < n; i++) {
            abi::SpeakerSegment seg{};
            lib_->speaker_segment_init(&seg);
            if (lib_->get_speaker_segment(diar_.session, i, &seg) == abi::kOk && seg.speaker_id > 0) {
                res.value.push_back({seg.speaker_id, seg.t0_ms, seg.t1_ms, seg.p});
            }
        }
        return res;
    }

private:
    std::mutex mu_;
    std::shared_ptr<TranscribeLibrary> lib_;
    std::string asr_path_;
    std::string diar_path_;
    LoadedModel asr_;
    LoadedModel diar_;
};

}  // namespace

TranscribeLibrary::~TranscribeLibrary() { close_lib(handle_); }

int select_transcribe_backend(size_t n_samples_16k) {
    if (const char* pref = tona::env::text("TONA_AUDIO_BACKEND"); pref && *pref) {
        const std::string mode(pref);
        if (mode == "auto") return abi::kBackendAuto;
        if (mode == "cpu") return abi::kBackendCpu;
    }
    const int64_t seconds = static_cast<int64_t>(n_samples_16k / kTargetSampleRate);
    return seconds <= kCpuDefaultMaxSeconds ? abi::kBackendCpu : abi::kBackendAuto;
}

std::string discover_transcribe_library(const std::string& explicit_path) {
    if (!explicit_path.empty()) return explicit_path;
    if (const char* env_lib = tona::env::text("TONA_TRANSCRIBE_LIB"); env_lib && *env_lib) return env_lib;
    std::error_code ec;
    const fs::path cwd = fs::current_path(ec);
    if (!ec) {
        if (const std::string found = find_under(cwd / "work" / "transcribe"); !found.empty()) return found;
    }
    return {};
}

AudioError TranscribeLibrary::load(const std::string& explicit_path) {
    if (handle_) return {};
    const std::string candidate = discover_transcribe_library(explicit_path);
    if (candidate.empty()) {
        return {AudioErrorKind::RuntimeMissing, "audio_runtime_missing",
                "Speech-to-text runtime (libtranscribe) is not installed. Run `scripts/transcribe.sh` or `tona setup` "
                "and set TONA_TRANSCRIBE_LIB."};
    }
    void* h = open_lib(candidate);
    if (!h) {
        return {AudioErrorKind::RuntimeMissing, "audio_runtime_missing",
                "Could not load speech-to-text runtime at " + candidate + ". Re-run `scripts/transcribe.sh`."};
    }
    bool ok = true;
    bind_sym(h, "transcribe_version", version_, ok);
    bind_sym(h, "transcribe_status_string", status_string_, ok);
    bind_sym(h, "transcribe_model_load_params_init", model_load_params_init, ok);
    bind_sym(h, "transcribe_session_params_init", session_params_init, ok);
    bind_sym(h, "transcribe_run_params_init", run_params_init, ok);
    bind_sym(h, "transcribe_segment_init", segment_init, ok);
    bind_sym(h, "transcribe_word_init", word_init, ok);
    bind_sym(h, "transcribe_speaker_segment_init", speaker_segment_init, ok);
    bind_sym(h, "transcribe_model_load_file", model_load_file, ok);
    bind_sym(h, "transcribe_model_free", model_free, ok);
    bind_sym(h, "transcribe_session_init", session_init, ok);
    bind_sym(h, "transcribe_session_free", session_free, ok);
    bind_sym(h, "transcribe_run", run, ok);
    bind_sym(h, "transcribe_full_text", full_text, ok);
    bind_sym(h, "transcribe_detected_language", detected_language, ok);
    bind_sym(h, "transcribe_n_segments", n_segments, ok);
    bind_sym(h, "transcribe_n_words", n_words, ok);
    bind_sym(h, "transcribe_n_speaker_segments", n_speaker_segments, ok);
    bind_sym(h, "transcribe_get_segment", get_segment, ok);
    bind_sym(h, "transcribe_get_word", get_word, ok);
    bind_sym(h, "transcribe_get_speaker_segment", get_speaker_segment, ok);
    if (!ok) {
        close_lib(h);
        return {AudioErrorKind::RuntimeMissing, "audio_runtime_missing",
                "Loaded " + candidate + " does not export the transcribe.cpp v0.5.2 C ABI."};
    }
    bool opt_ok = true;
    bind_sym(h, "transcribe_init_backends", init_backends_, opt_ok);
    if (init_backends_) {
        const std::string dir = fs::path(candidate).parent_path().string();
        (void)init_backends_(dir.c_str());
    }
    handle_ = h;
    path_ = candidate;
    return {};
}

std::string TranscribeLibrary::version() const {
    if (!version_) return {};
    const char* v = version_();
    return v ? std::string(v) : std::string{};
}

std::shared_ptr<AudioBackend> make_transcribe_backend(std::shared_ptr<TranscribeLibrary> lib,
                                                      std::string asr_model_path, std::string diar_model_path) {
    return std::make_shared<TranscribeBackend>(std::move(lib), std::move(asr_model_path), std::move(diar_model_path));
}

}  // namespace tona::audio
