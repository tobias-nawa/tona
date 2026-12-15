// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/cohere_v2/chunker.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <string_view>

namespace tona::models::audio::cohere_v2 {

namespace {

size_t find_min_energy_center(const float* pcm, size_t n_samples, size_t lo, size_t hi, size_t win) {
    if (lo >= hi || n_samples == 0) return std::min(lo, n_samples);
    const size_t half = win / 2;
    const size_t start_pos = (lo > half) ? (lo - half) : 0;
    const size_t end_pos = (n_samples - hi > half) ? (hi + half) : n_samples;
    if (end_pos <= start_pos || end_pos - start_pos <= win) return (lo + hi) / 2;

    double energy = 0.0;
    for (size_t i = start_pos; i < start_pos + win; ++i) {
        const double s = static_cast<double>(pcm[i]);
        energy += s * s;
    }

    double best_e = std::numeric_limits<double>::infinity();
    size_t best_center = (lo + hi) / 2;
    for (size_t s = start_pos; s + win <= end_pos; ++s) {
        const size_t center = s + half;
        if (center >= lo && center <= hi && energy < best_e) {
            best_e = energy;
            best_center = center;
        }
        if (s + win < end_pos) {
            const double leaving = static_cast<double>(pcm[s]);
            const double entering = static_cast<double>(pcm[s + win]);
            energy += entering * entering - leaving * leaving;
            if (energy < 0.0) energy = 0.0;
        }
    }
    return best_center;
}

std::string normalize_word(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (char ch : text) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c >= 0x80) {
            out.push_back(ch);
        } else if (std::isalnum(c)) {
            out.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    return out;
}

struct OverlapMatch {
    bool found = false;
    size_t prev_keep = 0;  // keep prev_words[0 .. prev_keep)
    size_t next_skip = 0;  // append next_words[next_skip .. end)
};

size_t match_run_len(const std::vector<std::string>& a, size_t i, const std::vector<std::string>& b, size_t j) {
    size_t len = 0;
    while (i + len < a.size() && j + len < b.size() && !a[i + len].empty() && a[i + len] == b[j + len]) {
        ++len;
    }
    return len;
}

std::vector<std::string> normalize_slice(const std::vector<AudioWord>& words, size_t lo, size_t hi) {
    std::vector<std::string> out(hi - lo);
    for (size_t i = 0; i < out.size(); ++i) out[i] = normalize_word(words[lo + i].text);
    return out;
}

bool is_better_overlap(size_t len, int64_t skew, size_t best_len, int64_t best_skew) {
    constexpr int64_t kMaxTimeSkewMs = 2000;
    if (skew > kMaxTimeSkewMs) return false;
    return len > best_len || (len == best_len && skew < best_skew);
}

// Finds the best matching word span inside the overlap window between accumulated words and the next chunk.
OverlapMatch find_word_overlap(const std::vector<AudioWord>& prev, const std::vector<AudioWord>& next,
                               int64_t next_start_ms, int64_t prev_end_ms) {
    OverlapMatch best;
    if (prev.empty() || next.empty()) return best;

    constexpr int64_t kMarginMs = 600;
    size_t prev_lo = prev.size();
    while (prev_lo > 0 && prev[prev_lo - 1].end_ms >= next_start_ms - kMarginMs) --prev_lo;
    size_t next_hi = 0;
    while (next_hi < next.size() && next[next_hi].start_ms <= prev_end_ms + kMarginMs) ++next_hi;
    if (prev_lo >= prev.size() || next_hi == 0) return best;

    const auto p_norm = normalize_slice(prev, prev_lo, prev.size());
    const auto n_norm = normalize_slice(next, 0, next_hi);

    size_t best_len = 0;
    int64_t best_skew = std::numeric_limits<int64_t>::max();
    for (size_t i = 0; i < p_norm.size(); ++i) {
        if (p_norm[i].empty()) continue;
        for (size_t j = 0; j < n_norm.size(); ++j) {
            if (p_norm[i] != n_norm[j]) continue;
            const size_t len = match_run_len(p_norm, i, n_norm, j);
            const int64_t skew = std::abs(prev[prev_lo + i].start_ms - next[j].start_ms);
            if (is_better_overlap(len, skew, best_len, best_skew)) {
                best_len = len;
                best_skew = skew;
                best = OverlapMatch{true, prev_lo + i, j};
            }
        }
    }
    return best;
}

std::string join_chunk_texts_fallback(const std::vector<ChunkResult>& chunks, bool no_space_language) {
    std::string out;
    for (const auto& c : chunks) {
        if (c.text.empty()) continue;
        if (!out.empty() && !no_space_language) out.push_back(' ');
        out.append(c.text);
    }
    return out;
}

void merge_by_time_cut(std::vector<AudioWord>& acc, const std::vector<AudioWord>& next, int64_t cut_ms) {
    while (!acc.empty()) {
        const int64_t mid = (acc.back().start_ms + acc.back().end_ms) / 2;
        if (mid < cut_ms) break;
        acc.pop_back();
    }
    for (const auto& w : next) {
        const int64_t mid = (w.start_ms + w.end_ms) / 2;
        if (mid >= cut_ms) acc.push_back(w);
    }
}

std::string join_words_text(const std::vector<AudioWord>& words, bool no_space_language) {
    std::string out;
    for (size_t i = 0; i < words.size(); ++i) {
        if (i > 0 && !no_space_language) out.push_back(' ');
        out.append(words[i].text);
    }
    return out;
}

}  // namespace

std::vector<ChunkSpan> plan_energy_chunks(const float* pcm16k, size_t n_samples, const ChunkerConfig& cfg) {
    std::vector<ChunkSpan> spans;
    if (!pcm16k || n_samples == 0 || cfg.sample_rate <= 0) return spans;

    constexpr double kMaxSamples = static_cast<double>(std::numeric_limits<int>::max());
    const double sr = static_cast<double>(cfg.sample_rate);
    const double raw_clip = (std::isfinite(cfg.max_clip_s) && cfg.max_clip_s > 0.0f)
                                ? (static_cast<double>(cfg.max_clip_s) * sr)
                                : kMaxSamples;
    const size_t max_clip = static_cast<size_t>(std::llround(std::clamp(raw_clip, 1.0, kMaxSamples)));
    if (n_samples <= max_clip) {
        spans.push_back(ChunkSpan{0, n_samples, 0});
        return spans;
    }

    const double raw_ov =
        (std::isfinite(cfg.overlap_s) && cfg.overlap_s > 0.0f) ? (static_cast<double>(cfg.overlap_s) * sr) : 0.0;
    const size_t overlap =
        std::min(max_clip / 2, static_cast<size_t>(std::llround(std::clamp(raw_ov, 0.0, kMaxSamples))));
    const size_t half_ov = overlap / 2;
    const size_t win = (cfg.energy_window_samples > 0) ? static_cast<size_t>(cfg.energy_window_samples) : 1;
    const size_t min_step = std::max<size_t>(1, max_clip - overlap);

    size_t pos = 0;
    while (pos < n_samples) {
        if (pos + max_clip >= n_samples) {
            spans.push_back(ChunkSpan{pos, n_samples, 0});
            break;
        }
        // Center the overlap zone around the quietest window inside [max_clip - 1.5*overlap, max_clip - 0.5*overlap].
        const size_t search_hi = pos + max_clip - half_ov;
        const size_t search_lo = (search_hi > overlap) ? std::max(pos + min_step / 2, search_hi - overlap) : pos;
        const size_t cut = find_min_energy_center(pcm16k, n_samples, search_lo, search_hi, win);
        const size_t chunk_end = std::min(n_samples, std::min(pos + max_clip, cut + half_ov));
        spans.push_back(ChunkSpan{pos, chunk_end, cut});
        const size_t next_pos = (cut > half_ov) ? (cut - half_ov) : 0;
        pos = std::max(pos + std::max<size_t>(1, min_step / 2), next_pos);
    }
    return spans;
}

void stitch_chunk_results(const std::vector<ChunkResult>& chunks, bool no_space_language, std::string& text_out,
                          std::vector<AudioWord>& words_out) {
    text_out.clear();
    words_out.clear();
    if (chunks.empty()) return;
    if (chunks.size() == 1) {
        text_out = chunks[0].text;
        words_out = chunks[0].words;
        return;
    }

    const bool all_have_words = std::all_of(chunks.begin(), chunks.end(),
                                            [](const ChunkResult& c) { return c.text.empty() || !c.words.empty(); });
    if (!all_have_words) {
        text_out = join_chunk_texts_fallback(chunks, no_space_language);
        return;
    }

    words_out = chunks[0].words;
    for (size_t idx = 1; idx < chunks.size(); ++idx) {
        const auto& prev_c = chunks[idx - 1];
        const auto& next_c = chunks[idx];
        if (next_c.words.empty()) continue;

        const OverlapMatch m = find_word_overlap(words_out, next_c.words, next_c.start_ms, prev_c.end_ms);
        if (m.found) {
            words_out.resize(m.prev_keep);
            words_out.insert(words_out.end(), next_c.words.begin() + static_cast<ptrdiff_t>(m.next_skip),
                             next_c.words.end());
        } else {
            const int64_t cut_ms = (prev_c.cut_ms > 0) ? prev_c.cut_ms : ((next_c.start_ms + prev_c.end_ms) / 2);
            merge_by_time_cut(words_out, next_c.words, cut_ms);
        }
    }
    text_out = join_words_text(words_out, no_space_language);
}

}  // namespace tona::models::audio::cohere_v2
