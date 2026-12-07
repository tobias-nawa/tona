// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/service.h"

#include <algorithm>
#include <filesystem>
#include <utility>

#include "base/env.h"
#include "media/audio/diarize_merge.h"
#include "media/audio/wav.h"

namespace tona::audio {

namespace fs = std::filesystem;

namespace {

std::string first_gguf_in(const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return {};
    std::vector<std::string> files;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (entry.is_regular_file(ec) && entry.path().extension() == ".gguf") files.push_back(entry.path().string());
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

}  // namespace

std::string resolve_audio_model_path(const std::string& model_id, const std::string& models_dir) {
    std::error_code ec;
    if (!model_id.empty() && fs::is_regular_file(model_id, ec)) return model_id;
    if (model_id == "nemotron-3-diarization") {
        if (const char* d = tona::env::text("TONA_AUDIO_DIARIZE_MODEL"); d && *d && fs::is_regular_file(d, ec))
            return d;
    } else if (const char* m = tona::env::text("TONA_AUDIO_MODEL"); m && *m && fs::is_regular_file(m, ec)) {
        return m;
    }
    const fs::path root(default_models_dir(models_dir));
    const std::string id = model_id.empty() ? std::string("parakeet-ultra") : model_id;
    if (const std::string direct = first_gguf_in(root / id); !direct.empty()) return direct;
    if (const std::string sub = first_gguf_in(root / "audio" / id); !sub.empty()) return sub;
    const fs::path flat = root / "audio" / (id + ".gguf");
    if (fs::is_regular_file(flat, ec)) return flat.string();
    return {};
}

AudioService::AudioService(ServiceConfig cfg) : cfg_(std::move(cfg)) {}

AudioService::AudioService(std::shared_ptr<AudioBackend> backend, ServiceConfig cfg)
    : cfg_(std::move(cfg)), injected_(std::move(backend)) {}

AudioResult<std::shared_ptr<AudioBackend>> AudioService::get_backend(const std::string& model_id) {
    std::lock_guard lk(mu_);
    AudioResult<std::shared_ptr<AudioBackend>> res;
    if (injected_) {
        res.value = injected_;
        return res;
    }
    const std::string effective_id = model_id.empty() ? cfg_.default_model : model_id;
    if (auto it = cache_.find(effective_id); it != cache_.end()) {
        res.value = it->second;
        return res;
    }
    if (!lib_) {
        auto lib = std::make_shared<TranscribeLibrary>();
        res.error = lib->load(cfg_.library_path);
        if (!res.ok()) return res;
        lib_ = std::move(lib);
    }
    const std::string asr_path = resolve_audio_model_path(effective_id, cfg_.models_dir);
    if (asr_path.empty()) {
        res.error = {AudioErrorKind::ModelMissing, "audio_runtime_missing",
                     "Audio model '" + effective_id +
                         "' is not installed yet. Run `tona setup` or place the GGUF under " +
                         default_models_dir(cfg_.models_dir) + "/" + effective_id + "/."};
        return res;
    }
    const std::string diar_path = resolve_audio_model_path(cfg_.diarization_model, cfg_.models_dir);
    auto backend = make_transcribe_backend(lib_, asr_path, diar_path);
    cache_[effective_id] = backend;
    res.value = std::move(backend);
    return res;
}

AudioResult<TranscriptionResult> AudioService::transcribe_bytes(std::string_view audio_bytes,
                                                                const std::string& filename,
                                                                const TranscribeRequest& req) {
    AudioResult<TranscriptionResult> res;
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
