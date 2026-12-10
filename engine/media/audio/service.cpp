// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/service.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <utility>

#include "base/env.h"
#include "media/audio/diarize_merge.h"
#include "media/audio/wav.h"
#include "models/audio/registry.h"

namespace tona::audio {

namespace fs = std::filesystem;

namespace {

bool is_ascii_alnum(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

bool is_contained_in(const fs::path& candidate, const fs::path& root) {
    std::error_code ec;
    const fs::path c_root = fs::weakly_canonical(root, ec);
    if (ec || c_root.empty()) return false;
    const fs::path c_cand = fs::weakly_canonical(candidate, ec);
    if (ec || c_cand.empty()) return false;
    auto rit = c_root.begin();
    auto cit = c_cand.begin();
    for (; rit != c_root.end(); ++rit, ++cit) {
        if (cit == c_cand.end() || *cit != *rit) return false;
    }
    return cit != c_cand.end();
}

std::string first_gguf_in(const fs::path& dir, const fs::path& root) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec) || !is_contained_in(dir, root)) return {};
    std::vector<std::string> files;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (entry.is_regular_file(ec) && entry.path().extension() == ".gguf" && is_contained_in(entry.path(), root)) {
            files.push_back(entry.path().string());
        }
    }
    std::sort(files.begin(), files.end());
    return files.empty() ? std::string{} : files.front();
}

std::string default_models_dir(const std::string& configured) {
    if (!configured.empty()) return configured;
    if (const char* env_dir = tona::env::text("TONA_AUDIO_MODELS_DIR"); env_dir && *env_dir) return env_dir;
    if (const char* env_dir = tona::env::text("TONA_MODELS_DIR"); env_dir && *env_dir) return env_dir;
    return "work/models";
}

bool use_native_audio_backend() {
    const char* flag = tona::env::text("TONA_AUDIO_NATIVE");
    return flag && flag[0] == '1' && flag[1] == '\0';
}

class NativeAsrBackend final : public AudioBackend {
public:
    NativeAsrBackend(std::unique_ptr<tona::models::audio::AudioModel> model, std::string diar_path)
        : model_(std::move(model)), diar_path_(std::move(diar_path)) {}

    AudioResult<TranscriptionResult> transcribe(const std::vector<float>& pcm16k,
                                                const TranscribeRequest& req) override {
        std::lock_guard lk(mu_);
        AudioResult<TranscriptionResult> res;
        try {
            tona::models::audio::AudioRunOptions opts;
            opts.language = req.language;
            opts.prompt = req.prompt;
            opts.word_timestamps = req.word_timestamps;
            const auto tr = model_->transcribe(pcm16k.data(), pcm16k.size(), opts);
            res.value.text = tr.text;
            res.value.language = tr.language;
            res.value.duration_s = tr.duration_s;
            for (const auto& w : tr.words) {
                res.value.words.push_back(Word{w.text, w.start_ms, w.end_ms, ""});
            }
            for (const auto& s : tr.segments) {
                Segment seg;
                seg.text = s.text;
                seg.start_ms = s.start_ms;
                seg.end_ms = s.end_ms;
                for (const auto& w : s.words) seg.words.push_back(Word{w.text, w.start_ms, w.end_ms, ""});
                res.value.segments.push_back(std::move(seg));
            }
        } catch (const std::exception& e) {
            res.error = {AudioErrorKind::InferenceFailed, "native_audio_failed", e.what()};
        }
        return res;
    }

    AudioResult<std::vector<SpeakerSpan>> diarize(const std::vector<float>& pcm16k, int max_speakers) override {
        std::lock_guard lk(mu_);
        AudioResult<std::vector<SpeakerSpan>> res;
        if (!diar_model_) {
            std::error_code ec;
            if (diar_path_.empty() || !fs::is_regular_file(diar_path_, ec)) {
                res.error = {AudioErrorKind::ModelMissing, "audio_model_missing",
                             "Audio diarization model not found. Install audio models via `tona setup`."};
                return res;
            }
            try {
                diar_model_ = tona::models::audio::load_cpu_model(diar_path_);
            } catch (const std::exception& e) {
                res.error = {AudioErrorKind::InferenceFailed, "native_diarize_load_failed", e.what()};
                return res;
            }
        }
        try {
            tona::models::audio::AudioRunOptions opts;
            opts.max_speakers = max_speakers;
            const auto spans = diar_model_->diarize(pcm16k.data(), pcm16k.size(), opts);
            res.value.reserve(spans.size());
            for (const auto& sp : spans) {
                res.value.push_back(SpeakerSpan{sp.speaker_id, sp.start_ms, sp.end_ms, sp.confidence});
            }
        } catch (const std::exception& e) {
            res.error = {AudioErrorKind::InferenceFailed, "native_diarize_failed", e.what()};
        }
        return res;
    }

private:
    std::mutex mu_;
    std::unique_ptr<tona::models::audio::AudioModel> model_;
    std::string diar_path_;
    std::unique_ptr<tona::models::audio::AudioModel> diar_model_;
};

}  // namespace

bool is_valid_audio_model_id(std::string_view model_id) {
    if (model_id.empty() || model_id.size() > 64) return false;
    if (!is_ascii_alnum(static_cast<unsigned char>(model_id.front()))) return false;
    if (model_id.contains("..")) return false;
    for (const char ch : model_id) {
        const auto c = static_cast<unsigned char>(ch);
        if (!is_ascii_alnum(c) && ch != '.' && ch != '_' && ch != '-') return false;
    }
    return true;
}

std::string resolve_audio_model_path(const std::string& model_id, const std::string& models_dir) {
    const std::string id = model_id.empty() ? std::string("parakeet-ultra") : model_id;
    if (!is_valid_audio_model_id(id)) return {};
    std::error_code ec;
    if (id == "nemotron-3-diarization") {
        if (const char* d = tona::env::text("TONA_AUDIO_DIARIZE_MODEL"); d && *d && fs::is_regular_file(d, ec))
            return d;
    } else if (const char* m = tona::env::text("TONA_AUDIO_MODEL"); m && *m && fs::is_regular_file(m, ec)) {
        return m;
    }
    const fs::path root(default_models_dir(models_dir));
    if (const std::string direct = first_gguf_in(root / id, root); !direct.empty()) return direct;
    if (const std::string sub = first_gguf_in(root / "audio" / id, root); !sub.empty()) return sub;
    const fs::path flat = root / "audio" / (id + ".gguf");
    if (fs::is_regular_file(flat, ec) && is_contained_in(flat, root)) return flat.string();
    return {};
}

AudioService::AudioService(ServiceConfig cfg) : cfg_(std::move(cfg)) {}

AudioService::AudioService(std::shared_ptr<AudioBackend> backend, ServiceConfig cfg)
    : cfg_(std::move(cfg)), injected_(std::move(backend)) {}

AudioResult<std::shared_ptr<AudioBackend>> AudioService::create_backend_locked(const std::string& asr_path) {
    AudioResult<std::shared_ptr<AudioBackend>> res;
    const std::string diar_path = !cfg_.diarization_model_path.empty()
                                      ? cfg_.diarization_model_path
                                      : resolve_audio_model_path(cfg_.diarization_model, cfg_.models_dir);
    if (use_native_audio_backend()) {
        try {
            res.value = std::make_shared<NativeAsrBackend>(tona::models::audio::load_cpu_model(asr_path), diar_path);
        } catch (const std::exception& e) {
            res.error = {AudioErrorKind::InferenceFailed, "native_audio_load_failed", e.what()};
        }
        return res;
    }
    if (!lib_) {
        auto lib = std::make_shared<TranscribeLibrary>();
        res.error = lib->load(cfg_.library_path);
        if (!res.ok()) return res;
        lib_ = std::move(lib);
    }
    res.value = make_transcribe_backend(lib_, asr_path, diar_path);
    return res;
}

AudioResult<std::shared_ptr<AudioBackend>> AudioService::get_backend(const std::string& model_id) {
    std::lock_guard lk(mu_);
    AudioResult<std::shared_ptr<AudioBackend>> res;
    if (!model_id.empty() && !is_valid_audio_model_id(model_id)) {
        res.error = {AudioErrorKind::InvalidInput, "invalid_model", "Audio model identifier is invalid"};
        return res;
    }
    if (injected_) {
        res.value = injected_;
        return res;
    }
    const std::string effective_id = model_id.empty() ? cfg_.default_model : model_id;
    if (!is_valid_audio_model_id(effective_id)) {
        res.error = {AudioErrorKind::InvalidInput, "invalid_model", "Audio model identifier is invalid"};
        return res;
    }
    if (auto it = cache_.find(effective_id); it != cache_.end()) {
        res.value = it->second;
        return res;
    }
    const std::string asr_path = (!cfg_.asr_model_path.empty() && effective_id == cfg_.default_model)
                                     ? cfg_.asr_model_path
                                     : resolve_audio_model_path(effective_id, cfg_.models_dir);
    if (asr_path.empty()) {
        res.error = {AudioErrorKind::ModelMissing, "audio_runtime_missing",
                     "Audio model '" + effective_id + "' is not installed yet. Run `tona setup`."};
        return res;
    }
    auto created = create_backend_locked(asr_path);
    if (!created.ok()) return created;
    if (cache_.size() >= kMaxCachedAudioBackends && !cache_order_.empty()) {
        cache_.erase(cache_order_.front());
        cache_order_.erase(cache_order_.begin());
    }
    cache_[effective_id] = created.value;
    cache_order_.push_back(effective_id);
    return created;
}

AudioResult<TranscriptionResult> AudioService::transcribe_bytes(std::string_view audio_bytes,
                                                                const std::string& filename,
                                                                const TranscribeRequest& req) {
    AudioResult<TranscriptionResult> res;
    if (!req.model.empty() && !is_valid_audio_model_id(req.model)) {
        res.error = {AudioErrorKind::InvalidInput, "invalid_model", "Audio model identifier is invalid"};
        return res;
    }
    if (audio_bytes.size() > kMaxUploadBytes) {
        res.error = {AudioErrorKind::PayloadTooLarge, "payload_too_large", "Audio file exceeds the 256 MB size limit"};
        return res;
    }
    auto pcm = decode_audio_to_pcm16k(audio_bytes, filename);
    if (!pcm.ok()) {
        res.error = std::move(pcm.error);
        return res;
    }
    auto backend = get_backend(req.model);
    if (!backend.ok()) {
        res.error = std::move(backend.error);
        return res;
    }
    auto asr = backend.value->transcribe(pcm.value, req);
    if (!asr.ok()) {
        res.error = std::move(asr.error);
        return res;
    }
    if (asr.value.duration_s <= 0.0) {
        asr.value.duration_s = static_cast<double>(pcm.value.size()) / static_cast<double>(kTargetSampleRate);
    }
    if (req.diarize) {
        auto diar = backend.value->diarize(pcm.value, req.max_speakers);
        if (!diar.ok()) {
            res.error = std::move(diar.error);
            return res;
        }
        merge_speakers(asr.value, diar.value, req.max_speakers);
    }
    res.value = std::move(asr.value);
    return res;
}

}  // namespace tona::audio
