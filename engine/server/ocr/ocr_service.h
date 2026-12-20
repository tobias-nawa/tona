// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Page reading for POST /v1/ocr (issue #1552): finds the installed OCR model, loads it on demand, serves one page at a
// time and unloads it after an idle period, like the speech models. It never touches the chat slot.
#pragma once

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>

#include "models/mineru/page_reader.h"

namespace tona::server {

// The folder name of the model in the models directory and the two files it holds
inline constexpr const char* kOcrModelId = "mineru-2.5-pro";
inline constexpr const char* kOcrTextFile = "MinerU2.5-Pro-2605-1.2B.Q8_0.gguf";
inline constexpr const char* kOcrProjectorFile = "MinerU2.5-Pro-2605-1.2B.mmproj-f16.gguf";

struct OcrFiles {
    std::string text_gguf, mmproj_gguf;
};

// <models_dir>/mineru-2.5-pro/ with both files present as regular files; nullopt when either is missing.
std::optional<OcrFiles> find_ocr_model(const std::string& models_dir);

// Loads the model from its files. Throws std::runtime_error with a plain message on failure.
using OcrReaderFactory = std::function<std::unique_ptr<mineru::BlockReader>(const OcrFiles&)>;

struct OcrConfig {
    std::string models_dir;
    // Opportunistic eviction on the next request, as for the speech models (0 disables it)
    std::chrono::milliseconds idle_unload{std::chrono::minutes(10)};
};

// A failure of the service with the HTTP status it maps to
struct OcrError : std::runtime_error {
    int status;
    OcrError(int s, const std::string& message) : std::runtime_error(message), status(s) {}
};

// Log line of a load: what the weights take on disk and in memory, and the cache of the language model.
// The cache arithmetic is for the 24-layer, 2-KV-head, 64-wide, 8192-token model of #1550 with f16 entries.
std::string ocr_memory_line(const OcrFiles& files);

class OcrService {
public:
    OcrService(OcrConfig cfg, OcrReaderFactory factory);

    bool installed() const;
    // Reads one page, one request at a time; loads the model first when it is not loaded. Throws OcrError (503 when no
    // model is installed, 500 when loading or reading fails) and mineru::Cancelled when `cancel` turns true.
    mineru::PageReading read_page(const mineru::Rgb& page, const std::atomic<bool>* cancel);
    // Drops the model when it has been idle for at least the configured time; returns whether it did.
    bool evict_idle();
    void unload();
    bool loaded() const;

    using Clock = std::function<std::chrono::steady_clock::time_point()>;
    void set_clock_for_test(Clock clock);

private:
    std::chrono::steady_clock::time_point now() const;

    OcrConfig cfg_;
    OcrReaderFactory factory_;
    mutable std::mutex mu_;  // guards the fields below
    std::unique_ptr<mineru::BlockReader> reader_;
    std::chrono::steady_clock::time_point last_used_{};
    Clock clock_;
    std::mutex run_mu_;  // one page at a time: the model keeps one cache
};

// The factory of this build: loads the model through tona::mineru::Model.
OcrReaderFactory default_ocr_reader_factory();

}  // namespace tona::server
