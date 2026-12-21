// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/service.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <filesystem>
#include <utility>

#include "base/env.h"
#include "base/host_mem.h"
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

class NativeAsrBackend final : public AudioBackend {
public:
    explicit NativeAsrBackend(std::unique_ptr<tona::models::audio::AudioModel> model) : model_(std::move(model)) {}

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
            res.value.notes = tr.notes;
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

    AudioResult<std::vector<SpeakerSpan>> diarize(const std::vector<float>& /*pcm16k*/, int /*max_speakers*/) override {
        AudioResult<std::vector<SpeakerSpan>> res;
        res.error = {AudioErrorKind::InferenceFailed, "native_diarize_unrouted",
                     "Native diarization is managed by AudioService"};
        return res;
    }

private:
    std::mutex mu_;
    std::unique_ptr<tona::models::audio::AudioModel> model_;
};

}  // namespace

struct AudioService::SharedDiarizer {
    std::mutex mu;
    std::unique_ptr<tona::models::audio::AudioModel> model;
};

AudioService::BackendLease::BackendLease(AudioService* svc, std::string id, std::shared_ptr<AudioBackend> backend)
    : svc_(svc), id_(std::move(id)), backend_(std::move(backend)) {}

AudioService::BackendLease::BackendLease(BackendLease&& other) noexcept
    : svc_(std::exchange(other.svc_, nullptr)), id_(std::move(other.id_)), backend_(std::move(other.backend_)) {}

AudioService::BackendLease& AudioService::BackendLease::operator=(BackendLease&& other) noexcept {
    if (this != &other) {
        release();
        svc_ = std::exchange(other.svc_, nullptr);
        id_ = std::move(other.id_);
        backend_ = std::move(other.backend_);
    }
    return *this;
}

AudioService::BackendLease::~BackendLease() { release(); }

void AudioService::BackendLease::release() noexcept {
    if (svc_) {
        svc_->release_backend(id_, backend_);
        svc_ = nullptr;
    }
    backend_.reset();
    id_.clear();
}

AudioService::DiarizerLease::DiarizerLease(AudioService* svc, std::shared_ptr<SharedDiarizer> diar)
    : svc_(svc), diar_(std::move(diar)) {}

AudioService::DiarizerLease::DiarizerLease(DiarizerLease&& other) noexcept
    : svc_(std::exchange(other.svc_, nullptr)), diar_(std::move(other.diar_)) {}

AudioService::DiarizerLease& AudioService::DiarizerLease::operator=(DiarizerLease&& other) noexcept {
    if (this != &other) {
        release();
        svc_ = std::exchange(other.svc_, nullptr);
        diar_ = std::move(other.diar_);
    }
    return *this;
}

AudioService::DiarizerLease::~DiarizerLease() { release(); }

void AudioService::DiarizerLease::release() noexcept {
    if (svc_) {
        svc_->release_diarizer(diar_);
        svc_ = nullptr;
    }
    diar_.reset();
}

size_t max_cached_audio_backends_for_ram(uint64_t host_ram_bytes) {
    constexpr size_t kMinCached = 1;
    constexpr size_t kMaxCached = 4;
    constexpr uint64_t kBytesPerSlot = 16ULL << 30;  // 1 slot on <= 16 GB, scaling up to 4 on 64+ GB
    if (host_ram_bytes == 0) return kMinCached;
    const size_t scaled = static_cast<size_t>(std::min<uint64_t>(host_ram_bytes / kBytesPerSlot, kMaxCached));
    return std::clamp(scaled, kMinCached, kMaxCached);
}

size_t default_max_cached_audio_backends() { return max_cached_audio_backends_for_ram(tona::base::total_ram_bytes()); }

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

std::string resolve_default_audio_model(const std::string& default_id, const std::string& models_dir,
                                        std::string* resolved_id) {
    const std::string primary = default_id.empty() ? std::string("parakeet-ultra") : default_id;
    if (const std::string p = resolve_audio_model_path(primary, models_dir); !p.empty()) {
        if (resolved_id) *resolved_id = primary;
        return p;
    }
    constexpr std::array<std::string_view, 2> kFallbacks = {"parakeet-ultra", "cohere-transcribe-2.0"};
    for (const std::string_view cand : kFallbacks) {
        if (cand == primary) continue;
        const std::string cand_str(cand);
        if (const std::string p = resolve_audio_model_path(cand_str, models_dir); !p.empty()) {
            if (resolved_id) *resolved_id = cand_str;
            return p;
        }
    }
    return {};
}

AudioService::AudioService(ServiceConfig cfg)
    : cfg_(std::move(cfg)),
      max_cached_(cfg_.max_cached_backends > 0 ? cfg_.max_cached_backends : default_max_cached_audio_backends()) {}

AudioService::AudioService(std::shared_ptr<AudioBackend> backend, ServiceConfig cfg)
    : cfg_(std::move(cfg)),
      max_cached_(cfg_.max_cached_backends > 0 ? cfg_.max_cached_backends : default_max_cached_audio_backends()),
      injected_(std::move(backend)) {}

AudioService::~AudioService() = default;

void AudioService::set_model_loader_for_test(ModelLoader loader) {
    std::lock_guard lk(mu_);
    model_loader_ = std::move(loader);
}

AudioResult<std::shared_ptr<AudioBackend>> AudioService::create_backend_locked(const std::string& asr_path) const {
    AudioResult<std::shared_ptr<AudioBackend>> res;
    try {
        auto model = model_loader_ ? model_loader_(asr_path) : tona::models::audio::load_cpu_model(asr_path);
        res.value = std::make_shared<NativeAsrBackend>(std::move(model));
    } catch (const std::exception& e) {
        res.error = {AudioErrorKind::InferenceFailed, "native_audio_load_failed", e.what()};
    }
    return res;
}

void AudioService::touch_order_locked(const std::string& id) {
    cache_order_.erase(std::remove(cache_order_.begin(), cache_order_.end(), id), cache_order_.end());
    cache_order_.push_back(id);
}

size_t AudioService::evict_idle_locked(std::chrono::milliseconds max_idle, std::chrono::steady_clock::time_point now) {
    size_t evicted = 0;
    for (auto it = cache_.begin(); it != cache_.end();) {
        if (it->second.in_use == 0 && now - it->second.last_used >= max_idle) {
            const std::string id = it->first;
            it = cache_.erase(it);
            cache_order_.erase(std::remove(cache_order_.begin(), cache_order_.end(), id), cache_order_.end());
            evicted++;
        } else {
            ++it;
        }
    }
    if (diar_model_ && diar_in_use_ == 0 && now - diar_last_used_ >= max_idle) {
        diar_model_.reset();
        evicted++;
    }
    return evicted;
}

size_t AudioService::evict_idle(std::chrono::milliseconds max_idle) {
    std::lock_guard lk(mu_);
    return evict_idle_locked(max_idle, now_locked());
}

void AudioService::unload_all() {
    std::lock_guard lk(mu_);
    cache_.clear();
    cache_order_.clear();
    diar_model_.reset();
    diar_in_use_ = 0;
}

void AudioService::release_backend(const std::string& id, const std::shared_ptr<AudioBackend>& backend) noexcept {
    std::lock_guard lk(mu_);
    if (auto it = cache_.find(id); it != cache_.end() && it->second.backend == backend) {
        if (it->second.in_use > 0) it->second.in_use--;
        it->second.last_used = now_locked();
        touch_order_locked(id);
    }
}

void AudioService::release_diarizer(const std::shared_ptr<SharedDiarizer>& diar) noexcept {
    std::lock_guard lk(mu_);
    if (diar_model_ == diar) {
        if (diar_in_use_ > 0) diar_in_use_--;
        diar_last_used_ = now_locked();
    }
}

size_t AudioService::cached_backend_count() const {
    std::lock_guard lk(mu_);
    return cache_.size();
}

bool AudioService::has_diar_model() const {
    std::lock_guard lk(mu_);
    return diar_model_ != nullptr;
}

size_t AudioService::diar_load_count() const {
    std::lock_guard lk(mu_);
    return diar_loads_;
}

namespace {

std::string resolve_backend_path(const ServiceConfig& cfg, bool use_default, std::string& effective_id) {
    if (!cfg.asr_model_path.empty() && effective_id == cfg.default_model) return cfg.asr_model_path;
    if (!use_default) return resolve_audio_model_path(effective_id, cfg.models_dir);
    std::string resolved_id;
    std::string path = resolve_default_audio_model(effective_id, cfg.models_dir, &resolved_id);
    if (!path.empty() && !resolved_id.empty()) effective_id = std::move(resolved_id);
    return path;
}

}  // namespace

void AudioService::evict_for_capacity_locked() {
    while (cache_.size() >= max_cached_) {
        const auto victim = std::find_if(cache_order_.begin(), cache_order_.end(), [&](const std::string& id) {
            const auto it = cache_.find(id);
            return it == cache_.end() || it->second.in_use == 0;
        });
        if (victim == cache_order_.end()) break;
        cache_.erase(*victim);
        cache_order_.erase(victim);
    }
}

AudioResult<AudioService::BackendLease> AudioService::get_backend(const std::string& model_id) {
    std::lock_guard lk(mu_);
    AudioResult<BackendLease> res;
    if (!model_id.empty() && !is_valid_audio_model_id(model_id)) {
        res.error = {AudioErrorKind::InvalidInput, "invalid_model", "Audio model identifier is invalid"};
        return res;
    }
    if (injected_) {
        res.value = BackendLease(nullptr, "", injected_);
        return res;
    }
    const bool use_default = model_id.empty() || model_id == cfg_.default_model;
    std::string effective_id = model_id.empty() ? cfg_.default_model : model_id;
    if (!is_valid_audio_model_id(effective_id)) {
        res.error = {AudioErrorKind::InvalidInput, "invalid_model", "Audio model identifier is invalid"};
        return res;
    }
    const auto now = now_locked();
    if (cfg_.idle_unload.count() > 0) (void)evict_idle_locked(cfg_.idle_unload, now);
    auto borrow_cached = [&](const std::string& id) -> bool {
        auto it = cache_.find(id);
        if (it == cache_.end()) return false;
        it->second.last_used = now;
        it->second.in_use++;
        touch_order_locked(id);
        res.value = BackendLease(this, id, it->second.backend);
        return true;
    };
    if (borrow_cached(effective_id)) return res;
    const std::string asr_path = resolve_backend_path(cfg_, use_default, effective_id);
    if (!asr_path.empty() && borrow_cached(effective_id)) return res;
    if (asr_path.empty()) {
        res.error = {AudioErrorKind::ModelMissing, "audio_runtime_missing",
                     "Audio model '" + effective_id + "' is not installed yet. Run `tona setup`."};
        return res;
    }
    auto created = create_backend_locked(asr_path);
    if (!created.ok()) {
        res.error = std::move(created.error);
        return res;
    }
    evict_for_capacity_locked();
    cache_[effective_id] = CacheEntry{created.value, now, 1};
    cache_order_.push_back(effective_id);
    res.value = BackendLease(this, effective_id, std::move(created.value));
    return res;
}

AudioResult<AudioService::DiarizerLease> AudioService::get_diarizer() {
    std::lock_guard lk(mu_);
    AudioResult<DiarizerLease> res;
    const auto now = now_locked();
    if (diar_model_) {
        diar_last_used_ = now;
        diar_in_use_++;
        res.value = DiarizerLease(this, diar_model_);
        return res;
    }
    const std::string diar_path = !cfg_.diarization_model_path.empty()
                                      ? cfg_.diarization_model_path
                                      : resolve_audio_model_path(cfg_.diarization_model, cfg_.models_dir);
    std::error_code ec;
    if (diar_path.empty() || !fs::is_regular_file(diar_path, ec)) {
        res.error = {AudioErrorKind::ModelMissing, "audio_model_missing",
                     "Audio diarization model not found. Install audio models via `tona setup`."};
        return res;
    }
    try {
        auto shared = std::make_shared<SharedDiarizer>();
        shared->model = model_loader_ ? model_loader_(diar_path) : tona::models::audio::load_cpu_model(diar_path);
        diar_model_ = shared;
        diar_last_used_ = now;
        diar_in_use_ = 1;
        diar_loads_++;
        res.value = DiarizerLease(this, std::move(shared));
    } catch (const std::exception& e) {
        res.error = {AudioErrorKind::InferenceFailed, "native_diarize_load_failed", e.what()};
    }
    return res;
}

AudioResult<std::vector<SpeakerSpan>> AudioService::diarize_native(const std::vector<float>& pcm16k, int max_speakers) {
    auto diar = get_diarizer();
    AudioResult<std::vector<SpeakerSpan>> res;
    if (!diar.ok()) {
        res.error = std::move(diar.error);
        return res;
    }
    std::lock_guard lk(diar.value->mu);
    try {
        tona::models::audio::AudioRunOptions opts;
        opts.max_speakers = max_speakers;
        const auto spans = diar.value->model->diarize(pcm16k.data(), pcm16k.size(), opts);
        res.value.reserve(spans.size());
        for (const auto& sp : spans) {
            res.value.push_back(SpeakerSpan{sp.speaker_id, sp.start_ms, sp.end_ms, sp.confidence});
        }
    } catch (const std::exception& e) {
        res.error = {AudioErrorKind::InferenceFailed, "native_diarize_failed", e.what()};
    }
    return res;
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
    AudioResult<TranscriptionResult> asr;
    {
        auto backend = get_backend(req.model);
        if (!backend.ok()) {
            res.error = std::move(backend.error);
            return res;
        }
        // Speaker labels are merged word by word: without word times a recording is one segment with one speaker
        TranscribeRequest asr_req = req;
        asr_req.word_timestamps = req.word_timestamps || req.diarize;
        asr = backend.value->transcribe(pcm.value, asr_req);
    }
    if (!asr.ok()) {
        res.error = std::move(asr.error);
        return res;
    }
    if (asr.value.duration_s <= 0.0) {
        asr.value.duration_s = static_cast<double>(pcm.value.size()) / static_cast<double>(kTargetSampleRate);
    }
    if (req.diarize) {
        auto diar =
            injected_ ? injected_->diarize(pcm.value, req.max_speakers) : diarize_native(pcm.value, req.max_speakers);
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
