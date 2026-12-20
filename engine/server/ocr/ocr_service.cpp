// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/ocr/ocr_service.h"

#include <cstdio>
#include <filesystem>

namespace tona::server {

namespace fs = std::filesystem;

namespace {

// Language model of MinerU 2.5 Pro (Qwen2-0.5B: 24 layers, 2 KV heads of 64, 8192-token context, f16 entries)
constexpr uint64_t kLayers = 24, kKvHeads = 2, kHeadDim = 64, kContext = 8192, kBytesPerEntry = 2;

double mib(uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

uint64_t size_of(const std::string& path) {
    std::error_code ec;
    const auto n = fs::file_size(path, ec);
    return ec ? 0 : static_cast<uint64_t>(n);
}

}  // namespace

std::optional<OcrFiles> find_ocr_model(const std::string& models_dir) {
    if (models_dir.empty()) return std::nullopt;
    const fs::path dir = fs::path(models_dir) / kOcrModelId;
    std::error_code ec;
    OcrFiles files{(dir / kOcrTextFile).string(), (dir / kOcrProjectorFile).string()};
    if (!fs::is_regular_file(files.text_gguf, ec) || !fs::is_regular_file(files.mmproj_gguf, ec)) return std::nullopt;
    return files;
}

std::string ocr_memory_line(const OcrFiles& files) {
    const uint64_t text = size_of(files.text_gguf), proj = size_of(files.mmproj_gguf);
    const uint64_t kv = kLayers * 2 * kKvHeads * kHeadDim * kContext * kBytesPerEntry;
    char buf[200];
    std::snprintf(buf, sizeof buf,
                  "ocr: %s loaded, weights %.0f MiB (text %.0f + projector %.0f), cache up to %.0f MiB", kOcrModelId,
                  mib(text + proj), mib(text), mib(proj), mib(kv));
    return buf;
}

OcrService::OcrService(OcrConfig cfg, OcrReaderFactory factory) : cfg_(std::move(cfg)), factory_(std::move(factory)) {}

bool OcrService::installed() const { return find_ocr_model(cfg_.models_dir).has_value(); }

std::chrono::steady_clock::time_point OcrService::now() const {
    return clock_ ? clock_() : std::chrono::steady_clock::now();
}

void OcrService::set_clock_for_test(Clock clock) {
    std::lock_guard lk(mu_);
    clock_ = std::move(clock);
}

bool OcrService::loaded() const {
    std::lock_guard lk(mu_);
    return reader_ != nullptr;
}

void OcrService::unload() {
    std::lock_guard run(run_mu_);
    std::lock_guard lk(mu_);
    reader_.reset();
}

bool OcrService::evict_idle() {
    if (cfg_.idle_unload.count() <= 0) return false;
    std::lock_guard run(run_mu_);
    std::lock_guard lk(mu_);
    if (!reader_ || now() - last_used_ < cfg_.idle_unload) return false;
    reader_.reset();
    return true;
}

mineru::PageReading OcrService::read_page(const mineru::Rgb& page, const std::atomic<bool>* cancel) {
    const auto files = find_ocr_model(cfg_.models_dir);
    if (!files) {
        throw OcrError(503,
                       "No model for reading documents is installed. Run tona setup and tick Read scanned documents.");
    }
    std::lock_guard run(run_mu_);
    mineru::BlockReader* reader = nullptr;
    {
        std::lock_guard lk(mu_);
        // A model idle for too long goes first, so that a load after a long pause starts from an empty slot
        if (reader_ && cfg_.idle_unload.count() > 0 && now() - last_used_ >= cfg_.idle_unload) reader_.reset();
        if (!reader_) {
            try {
                reader_ = factory_(*files);
            } catch (const std::exception& e) {
                throw OcrError(500, std::string("The model for reading documents could not be loaded: ") + e.what());
            }
            if (!reader_) throw OcrError(500, "The model for reading documents could not be loaded.");
            std::fprintf(stderr, "%s\n", ocr_memory_line(*files).c_str());
        }
        reader = reader_.get();
    }
    try {
        mineru::PageReading out = mineru::read_page(page, *reader, cancel);
        std::lock_guard lk(mu_);
        last_used_ = now();
        return out;
    } catch (const mineru::Cancelled&) {
        throw;
    } catch (const std::exception& e) {
        throw OcrError(500, std::string("Reading the page failed: ") + e.what());
    }
}

OcrReaderFactory default_ocr_reader_factory() {
    return [](const OcrFiles&) -> std::unique_ptr<mineru::BlockReader> {
        throw std::runtime_error("this build has no model for reading documents");
    };
}

}  // namespace tona::server
