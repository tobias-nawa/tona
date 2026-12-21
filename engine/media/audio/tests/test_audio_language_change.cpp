// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Cohere Transcribe 2.0 on a recording that changes its language: a German sentence followed by an English one,
// with no gap and with a pause of 7 s, must give both sentences. Needs the model file and two speech clips
// (arguments: model.gguf german.wav english.wav); registered only when they exist.
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "media/audio/wav.h"
#include "models/audio/registry.h"

namespace {

std::vector<float> read_pcm(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto pcm = tona::audio::decode_audio_to_pcm16k(bytes, path);
    if (!pcm.ok()) {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        return {};
    }
    return pcm.value;
}

std::string lower(std::string s) {
    std::ranges::transform(s, s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string alone(tona::models::audio::AudioModel& model, const std::vector<float>& pcm) {
    tona::models::audio::AudioRunOptions opts;
    opts.n_threads = 8;
    return model.transcribe(pcm.data(), pcm.size(), opts).text;
}

// `first_text` is what the first clip gives alone: it must come back verbatim (spacing, hyphens, punctuation).
bool check_case(tona::models::audio::AudioModel& model, const std::vector<float>& first,
                const std::vector<float>& second, size_t gap_samples, const char* label,
                const std::string& first_text) {
    std::vector<float> pcm = first;
    pcm.insert(pcm.end(), gap_samples, 0.0f);
    pcm.insert(pcm.end(), second.begin(), second.end());
    tona::models::audio::AudioRunOptions opts;
    opts.n_threads = 8;
    const auto out = model.transcribe(pcm.data(), pcm.size(), opts);
    const std::string text = lower(out.text);
    const bool german = text.contains("romantik");
    const bool english = text.contains("romanticism");
    std::printf("%s: german=%d english=%d notes=%zu\n  %s\n", label, german, english, out.notes.size(),
                out.text.c_str());
    const bool verbatim = text.contains(lower(first_text));
    const bool one_sentence = !text.contains("determinism. drawn");
    if (!verbatim)
        std::printf("  the text of the first clip alone is not part of the result:\n  %s\n", first_text.c_str());
    if (!one_sentence) std::printf("  a sentence split by a pause came back in two parts\n");
    return german && english && verbatim && one_sentence;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s model.gguf german.wav english.wav\n", argv[0]);
        return 2;
    }
    if (!std::filesystem::exists(argv[1]) || !std::filesystem::exists(argv[2]) || !std::filesystem::exists(argv[3])) {
        std::printf("audio_language_change: model or clips not present, skipped\n");
        return 77;  // ctest SKIP_RETURN_CODE: a skip, not a pass
    }
    const auto model = tona::models::audio::load_cpu_model(argv[1]);
    const auto german = read_pcm(argv[2]);
    const auto english = read_pcm(argv[3]);
    if (!model || german.empty() || english.empty()) return 2;

    const std::string german_text = alone(*model, german);
    bool ok = check_case(*model, german, english, 0, "german then english, no gap", german_text);
    ok = check_case(*model, german, english, size_t{7} * 16000, "german then english, 7 s gap", german_text) && ok;
    ok = check_case(*model, english, german, 0, "english then german, no gap", german_text) && ok;
    return ok ? 0 : 1;
}
