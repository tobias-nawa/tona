// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// MinerU 2.5 Pro (arch id "mineru25"): Qwen2-VL vision encoder + Qwen2-0.5B language model on the CPU, for reading
// document pages. Public interface of engine/models/mineru/ (issue #1551); the page pipeline (#1552) calls only this.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace tona::mineru {

inline constexpr const char* kArchId = "mineru25";

// Interleaved 8-bit RGB, row-major, no padding: data[(y * width + x) * 3 + c]. The model does not own the pixels.
struct ImageRgb {
    const uint8_t* data = nullptr;
    int width = 0;
    int height = 0;
};

struct Sampling {
    float temperature = 0.0f;  // <= 0: greedy (argmax after the penalties below)
    int top_k = 1;             // 0: all tokens; used only when temperature > 0
    float top_p = 1.0f;
    // Like transformers: divide positive logits, multiply negative ones, for every token of the sequence incl. prompt
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;   // llama.cpp semantics: subtracted once per distinct generated token
    float frequency_penalty = 0.0f;  // subtracted per occurrence among the generated tokens
    int penalty_last_n = 0;          // window of presence and frequency penalty in tokens; 0: all generated tokens
    // 0: off; n: ban a token that would repeat an n-gram of the whole sequence, prompt and image tokens included, as
    // transformers' NoRepeatNGramLogitsProcessor does
    int no_repeat_ngram_size = 0;
    uint64_t seed = 0;  // used only when temperature > 0
};

struct GenerateRequest {
    ImageRgb image;      // the page or the crop; empty (data == nullptr) runs the language model on the text alone
    std::string prompt;  // user text after the image, e.g. "\nLayout Detection:" or "\nText Recognition:"
    std::string system_prompt = "You are a helpful assistant.";
    int max_tokens = 4096;  // new tokens; cut to what is left of the 8192 context after the prompt
    Sampling sampling;
    // Polled between tokens and between vision layers; when it turns true generate() returns what it has
    const std::atomic<bool>* cancel = nullptr;
    // Called with each new piece of text (UTF-8 may be split between calls); optional
    std::function<void(std::string_view)> on_text;
};

enum class FinishReason { Stop, Length, Cancelled };

struct GenerateResult {
    std::string text;  // the end of turn and end of text tokens are removed; other special tokens stay (layout output)
    FinishReason finish = FinishReason::Stop;
    int prompt_tokens = 0;  // including the image tokens
    int image_tokens = 0;
    int new_tokens = 0;
};

struct GpuOffer;  // gpu_reader.h

struct LoadOptions {
    int n_threads = 0;           // 0: TONA_READER_THREADS or a share of the cores (at most 8)
    bool deterministic = false;  // also on when TONA_DETERMINISTIC=1
    bool oracle = false;         // FP32 reference path (slow); the parity tests use it
    // The card the reader may use (null: the CPU path). Not used with `oracle`.
    std::shared_ptr<const GpuOffer> gpu;
};

class Model {
public:
    virtual ~Model() = default;

    // Loads the text model (qwen2vl keys) and the vision projector (clip keys) and checks that they belong together.
    // Throws std::runtime_error with a plain message when a file is missing, is not the expected architecture, or
    // does not match its partner.
    static std::unique_ptr<Model> load(const std::string& text_gguf, const std::string& mmproj_gguf,
                                       const LoadOptions& opts = {});

    // One request at a time per Model (the KV cache is per Model). Throws std::runtime_error on invalid input.
    virtual GenerateResult generate(const GenerateRequest& req) = 0;

    // Independent requests as one batched run when the compute path has one (batch_size() > 1); otherwise one after the
    // other. The results come back in the order of the requests.
    virtual std::vector<GenerateResult> generate_many(const std::vector<GenerateRequest>& reqs) {
        std::vector<GenerateResult> out;
        out.reserve(reqs.size());
        for (const GenerateRequest& r : reqs) out.push_back(generate(r));
        return out;
    }
    // Requests one generate_many call takes at once without a loop (1 on the CPU path)
    virtual int batch_size() const { return 1; }
    // A new page starts (see Engine::begin_page)
    virtual void begin_page() {}
    virtual void begin_page(const std::atomic<bool>* /*cancel*/) { begin_page(); }
    // See Engine::begin_region
    virtual void begin_region(int /*calls_left*/) {}
};

// Resizes interleaved RGB with the bicubic filter of PIL (Image.Resampling.BICUBIC), including the support widening
// when shrinking: what mineru_vl_utils does before the model (layout view 1036 x 1036, small blocks). Output is
// out_w * out_h * 3 bytes.
std::vector<uint8_t> resize_rgb_bicubic(const ImageRgb& in, int out_w, int out_h);

}  // namespace tona::mineru
