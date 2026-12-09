// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/transcribe_dyn.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <limits>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#endif

#include "base/env.h"
#include "base/runtime_env.h"

namespace tona::audio {

namespace fs = std::filesystem;

namespace {

#ifdef _WIN32
constexpr const char* kLibName = "transcribe.dll";
void* open_lib(const std::string& p) {
    std::error_code ec;
    const fs::path abs = fs::absolute(p, ec);
    if (!ec) {
        // Search next to transcribe.dll first so companion ggml*.dll load regardless of cwd or TONA_TRANSCRIBE_LIB.
        if (HMODULE h = LoadLibraryExA(abs.string().c_str(), nullptr,
                                       LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)) {
            return reinterpret_cast<void*>(h);
        }
    }
    return reinterpret_cast<void*>(LoadLibraryA(p.c_str()));
}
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

// Directory of the running binary with symlinks resolved (release installs place libtranscribe next to tona-server).
fs::path current_executable_dir() {
    std::error_code ec;
#if defined(_WIN32)
    char buf[32768];
    const DWORD n = GetModuleFileNameA(nullptr, buf, sizeof buf);
    if (n == 0 || n >= sizeof buf) return {};
    const fs::path exe = fs::weakly_canonical(std::string(buf, n), ec);
#elif defined(__APPLE__)
    uint32_t n = 0;
    _NSGetExecutablePath(nullptr, &n);
    if (n == 0) return {};
    std::string p(n, '\0');
    if (_NSGetExecutablePath(p.data(), &n) != 0) return {};
    p.resize(std::strlen(p.c_str()));
    const fs::path exe = fs::weakly_canonical(p, ec);
#else
    const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
#endif
    return ec ? fs::path{} : exe.parent_path();
}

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
    std::vector<std::string> hits;
    for (fs::recursive_directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec)) {
        if (it.depth() > 4) {
            it.disable_recursion_pending();
            continue;
        }
        if (it->is_regular_file(ec) && it->path().filename() == kLibName) hits.push_back(it->path().string());
    }
    if (hits.empty()) return {};
    // Pick highest release directory lexicographically (e.g. v0.6.0 over v0.5.2).
    std::sort(hits.begin(), hits.end());
    return hits.back();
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

struct LoadedDiarizeModel {
    std::shared_ptr<TranscribeLibrary> lib;
    abi::Model* model = nullptr;
    abi::DiarizeSession* session = nullptr;
    int backend = abi::kBackendCpu;

    ~LoadedDiarizeModel() { reset(); }
    void reset() {
        if (session && lib && lib->diarize_session_free) lib->diarize_session_free(session);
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

bool check_struct_size(uint64_t reported, size_t expected, bool allow_smaller) {
    if (reported == 0) return false;
    return allow_smaller ? (reported <= expected) : (reported == expected);
}

bool verify_abi_sizes(const TranscribeLibrary& lib, bool check_diarize) {
    abi::ModelLoadParams mp{};
    abi::SessionParams sp{};
    abi::RunParams rp{};
    abi::Segment seg{};
    abi::Word word{};
    abi::SpeakerSegment spk{};
    lib.model_load_params_init(&mp);
    lib.session_params_init(&sp);
    lib.run_params_init(&rp);
    lib.segment_init(&seg);
    lib.word_init(&word);
    lib.speaker_segment_init(&spk);

    bool ok =
        check_struct_size(mp.struct_size, sizeof(mp), false) && check_struct_size(sp.struct_size, sizeof(sp), false) &&
        check_struct_size(rp.struct_size, sizeof(rp), true) && check_struct_size(seg.struct_size, sizeof(seg), false) &&
        check_struct_size(word.struct_size, sizeof(word), false) &&
        check_struct_size(spk.struct_size, sizeof(spk), false);
    if (ok && check_diarize) {
        abi::DiarizeSessionParams dsp{};
        abi::DiarizeParams dp{};
        lib.diarize_session_params_init(&dsp);
        lib.diarize_params_init(&dp);
        ok = check_struct_size(dsp.struct_size, sizeof(dsp), false) &&
             check_struct_size(dp.struct_size, sizeof(dp), false);
    }
    return ok;
}

AudioError load_model_handle(const TranscribeLibrary& lib, const std::string& model_path, int backend, const char* role,
                             abi::Model*& out_model) {
    std::error_code ec;
    if (model_path.empty() || !fs::is_regular_file(model_path, ec)) {
        return {AudioErrorKind::ModelMissing, "audio_model_missing",
                std::string("Audio ") + role +
                    " model not found. Install audio models via `tona setup` or set TONA_AUDIO_MODEL."};
    }
    abi::ModelLoadParams mp{};
    lib.model_load_params_init(&mp);
    mp.backend = backend;
    const abi::Status mst = lib.model_load_file(model_path.c_str(), &mp, &out_model);
    if (mst != abi::kOk || !out_model) {
        out_model = nullptr;
        return {AudioErrorKind::InferenceFailed, "audio_model_load_failed",
                std::string("Failed to load audio ") + role + " model: " + status_text(lib, mst)};
    }
    return {};
}

AudioError ensure_asr_loaded(LoadedModel& slot, const std::string& model_path, int backend) {
    if (slot.model && slot.session && slot.backend == backend) return {};
    slot.reset();
    if (AudioError err = load_model_handle(*slot.lib, model_path, backend, "transcription", slot.model); !err.ok())
        return err;
    abi::SessionParams sp{};
    slot.lib->session_params_init(&sp);
    sp.n_threads = select_asr_threads(runtime_env::detect_physical_cores());
    const abi::Status sst = slot.lib->session_init(slot.model, &sp, &slot.session);
    if (sst != abi::kOk || !slot.session) {
        slot.reset();
        return {AudioErrorKind::InferenceFailed, "audio_session_failed",
                "Failed to initialize audio session: " + status_text(*slot.lib, sst)};
    }
    slot.backend = backend;
    return {};
}

AudioError ensure_diarize_loaded(LoadedDiarizeModel& slot, const std::string& model_path, int backend) {
    if (slot.model && slot.session && slot.backend == backend) return {};
    if (!slot.lib->has_diarize_api()) {
        return {AudioErrorKind::RuntimeMissing, "audio_runtime_missing",
                "Installed libtranscribe does not export the v0.6.0 diarization API. Run `tona update` or reinstall "
                "Tona."};
    }
    slot.reset();
    if (AudioError err = load_model_handle(*slot.lib, model_path, backend, "diarization", slot.model); !err.ok())
        return err;
    abi::DiarizeSessionParams dsp{};
    slot.lib->diarize_session_params_init(&dsp);
    dsp.n_threads = 1;  // Nemotron-3-Diarization runs at 26x+ RT on 1 CPU thread
    const abi::Status sst = slot.lib->diarize_session_init(slot.model, &dsp, &slot.session);
    if (sst != abi::kOk || !slot.session) {
        slot.reset();
        return {AudioErrorKind::InferenceFailed, "audio_diarization_failed",
                "Failed to initialize speaker diarization session: " + status_text(*slot.lib, sst)};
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
        if (pcm16k.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            res.error = {AudioErrorKind::PayloadTooLarge, "audio_too_long",
                         "Audio sample count exceeds maximum supported size"};
            return res;
        }
        const int backend = select_transcribe_backend(pcm16k.size());
        res.error = ensure_asr_loaded(asr_, asr_path_, backend);
        if (!res.ok()) return res;

        abi::RunParams rp{};
        lib_->run_params_init(&rp);
        rp.task = abi::kTaskTranscribe;
        rp.timestamps = (req.word_timestamps || req.diarize) ? abi::kTimestampsWord : abi::kTimestampsAuto;
        rp.diarize = abi::kDiarizeDefault;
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
        if (pcm16k.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            res.error = {AudioErrorKind::PayloadTooLarge, "audio_too_long",
                         "Audio sample count exceeds maximum supported size"};
            return res;
        }
        // Nemotron-3-Diarization (~109 MB) runs at 26x+ RT on 1 CPU thread without touching LLM VRAM.
        res.error = ensure_diarize_loaded(diar_, diar_path_, abi::kBackendCpu);
        if (!res.ok()) return res;

        abi::DiarizeParams dp{};
        lib_->diarize_params_init(&dp);
        const abi::Status st = lib_->diarize_run(diar_.session, pcm16k.data(), static_cast<int>(pcm16k.size()), &dp);
        if (st != abi::kOk) {
            res.error = {AudioErrorKind::InferenceFailed, "audio_diarization_failed",
                         "Speaker diarization failed: " + status_text(*lib_, st)};
            return res;
        }
        const int n = lib_->diarize_n_segments(diar_.session);
        for (int i = 0; i < n; i++) {
            abi::SpeakerSegment seg{};
            lib_->speaker_segment_init(&seg);
            if (lib_->diarize_get_segment(diar_.session, i, &seg) == abi::kOk && seg.speaker_id > 0) {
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
    LoadedDiarizeModel diar_;
};

bool bind_core_symbols(void* h, TranscribeLibrary& lib, abi::FnVersion& version, abi::FnStatusString& status_str) {
    bool ok = true;
    bind_sym(h, "transcribe_version", version, ok);
    bind_sym(h, "transcribe_status_string", status_str, ok);
    bind_sym(h, "transcribe_model_load_params_init", lib.model_load_params_init, ok);
    bind_sym(h, "transcribe_session_params_init", lib.session_params_init, ok);
    bind_sym(h, "transcribe_run_params_init", lib.run_params_init, ok);
    bind_sym(h, "transcribe_segment_init", lib.segment_init, ok);
    bind_sym(h, "transcribe_word_init", lib.word_init, ok);
    bind_sym(h, "transcribe_speaker_segment_init", lib.speaker_segment_init, ok);
    bind_sym(h, "transcribe_model_load_file", lib.model_load_file, ok);
    bind_sym(h, "transcribe_model_free", lib.model_free, ok);
    bind_sym(h, "transcribe_session_init", lib.session_init, ok);
    bind_sym(h, "transcribe_session_free", lib.session_free, ok);
    bind_sym(h, "transcribe_run", lib.run, ok);
    bind_sym(h, "transcribe_full_text", lib.full_text, ok);
    bind_sym(h, "transcribe_detected_language", lib.detected_language, ok);
    bind_sym(h, "transcribe_n_segments", lib.n_segments, ok);
    bind_sym(h, "transcribe_n_words", lib.n_words, ok);
    bind_sym(h, "transcribe_n_speaker_segments", lib.n_speaker_segments, ok);
    bind_sym(h, "transcribe_get_segment", lib.get_segment, ok);
    bind_sym(h, "transcribe_get_word", lib.get_word, ok);
    bind_sym(h, "transcribe_get_speaker_segment", lib.get_speaker_segment, ok);
    return ok;
}

void bind_diarize_symbols(void* h, TranscribeLibrary& lib, bool& has_diarize) {
    has_diarize = true;
    bind_sym(h, "transcribe_diarize_session_params_init", lib.diarize_session_params_init, has_diarize);
    bind_sym(h, "transcribe_diarize_params_init", lib.diarize_params_init, has_diarize);
    bind_sym(h, "transcribe_diarize_session_init", lib.diarize_session_init, has_diarize);
    bind_sym(h, "transcribe_diarize_session_free", lib.diarize_session_free, has_diarize);
    bind_sym(h, "transcribe_diarize_run", lib.diarize_run, has_diarize);
    bind_sym(h, "transcribe_diarize_n_segments", lib.diarize_n_segments, has_diarize);
    bind_sym(h, "transcribe_diarize_get_segment", lib.diarize_get_segment, has_diarize);
}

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

std::string discover_transcribe_library_in(const std::string& explicit_path, const std::string& exe_dir,
                                           const std::string& cwd) {
    if (!explicit_path.empty()) return explicit_path;
    if (const char* env_lib = tona::env::text("TONA_TRANSCRIBE_LIB"); env_lib && *env_lib) return env_lib;
    std::error_code ec;
    if (!exe_dir.empty()) {
        const fs::path adjacent = fs::path(exe_dir) / kLibName;
        if (fs::is_regular_file(adjacent, ec)) return adjacent.string();
    }
    if (!cwd.empty()) {
        if (const std::string found = find_under(fs::path(cwd) / "work" / "transcribe"); !found.empty()) return found;
    }
    return {};
}

std::string discover_transcribe_library(const std::string& explicit_path) {
    std::error_code ec;
    const fs::path cwd = fs::current_path(ec);
    return discover_transcribe_library_in(explicit_path, current_executable_dir().string(),
                                          ec ? std::string{} : cwd.string());
}

AudioError TranscribeLibrary::load(const std::string& explicit_path) {
    if (handle_) return {};
    const std::string candidate = discover_transcribe_library(explicit_path);
    if (candidate.empty()) {
        return {AudioErrorKind::RuntimeMissing, "audio_runtime_missing",
                "Speech-to-text runtime (libtranscribe) is missing next to tona-server. Run `tona update` or "
                "`tona setup`, or set TONA_TRANSCRIBE_LIB."};
    }
    void* h = open_lib(candidate);
    if (!h) {
        return {AudioErrorKind::RuntimeMissing, "audio_runtime_missing",
                "Could not load speech-to-text runtime at " + candidate +
                    ". Run `tona update` or check TONA_TRANSCRIBE_LIB."};
    }
    if (!bind_core_symbols(h, *this, version_, status_string_)) {
        close_lib(h);
        return {AudioErrorKind::RuntimeMissing, "audio_runtime_missing",
                "Loaded " + candidate + " does not export the transcribe.cpp v0.6.0 C ABI."};
    }
    bind_diarize_symbols(h, *this, has_diarize_api_);
    if (!verify_abi_sizes(*this, has_diarize_api_)) {
        close_lib(h);
        has_diarize_api_ = false;
        return {AudioErrorKind::RuntimeMissing, "audio_runtime_missing",
                "Loaded " + candidate + " failed transcribe.cpp v0.6.0 ABI struct size verification."};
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

int select_asr_threads(int physical_cores) {
    if (const int64_t n = env::integer("TONA_AUDIO_THREADS", 0); n > 0) return static_cast<int>(n);
    return std::max(1, physical_cores / 2);
}

std::shared_ptr<AudioBackend> make_transcribe_backend(std::shared_ptr<TranscribeLibrary> lib,
                                                      std::string asr_model_path, std::string diar_model_path) {
    return std::make_shared<TranscribeBackend>(std::move(lib), std::move(asr_model_path), std::move(diar_model_path));
}

}  // namespace tona::audio
