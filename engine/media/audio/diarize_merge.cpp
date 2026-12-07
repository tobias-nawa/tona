// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/diarize_merge.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <set>

namespace tona::audio {

namespace {

constexpr int64_t kNearestToleranceMs = 500;

std::vector<SpeakerSpan> filter_spans(const std::vector<SpeakerSpan>& spans, int max_speakers) {
    std::vector<SpeakerSpan> valid;
    for (const SpeakerSpan& s : spans) {
        if (s.speaker_id > 0 && s.end_ms > s.start_ms) valid.push_back(s);
    }
    if (max_speakers <= 0 || valid.empty()) return valid;
    std::map<int, int64_t> duration_by_speaker;
    for (const SpeakerSpan& s : valid) duration_by_speaker[s.speaker_id] += (s.end_ms - s.start_ms);
    if (static_cast<int>(duration_by_speaker.size()) <= max_speakers) return valid;
    std::vector<std::pair<int, int64_t>> ranked(duration_by_speaker.begin(), duration_by_speaker.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    std::set<int> keep;
    for (int i = 0; i < max_speakers; i++) keep.insert(ranked[static_cast<size_t>(i)].first);
    std::vector<SpeakerSpan> kept;
    for (const SpeakerSpan& s : valid) {
        if (keep.contains(s.speaker_id)) kept.push_back(s);
    }
    return kept;
}

int best_overlapping_speaker(int64_t lo, int64_t hi, const std::vector<SpeakerSpan>& spans) {
    std::map<int, int64_t> overlap_by_speaker;
    std::map<int, int64_t> first_start_by_speaker;
    for (const SpeakerSpan& s : spans) {
        const int64_t ov = std::min(hi, s.end_ms) - std::max(lo, s.start_ms);
        if (ov <= 0) continue;
        overlap_by_speaker[s.speaker_id] += ov;
        auto it = first_start_by_speaker.find(s.speaker_id);
        if (it == first_start_by_speaker.end() || s.start_ms < it->second)
            first_start_by_speaker[s.speaker_id] = s.start_ms;
    }
    int best_id = 0;
    int64_t best_ov = -1;
    int64_t best_start = 0;
    for (const auto& [id, ov] : overlap_by_speaker) {
        const int64_t s0 = first_start_by_speaker[id];
        const bool tie_win = ov == best_ov && (s0 < best_start || (s0 == best_start && id < best_id));
        if (ov > best_ov || tie_win) {
            best_id = id;
            best_ov = ov;
            best_start = s0;
        }
    }
    return best_id;
}

int nearest_speaker(int64_t mid, const std::vector<SpeakerSpan>& spans) {
    int best_id = 0;
    int64_t best_dist = kNearestToleranceMs + 1;
    for (const SpeakerSpan& s : spans) {
        const int64_t dist = mid < s.start_ms ? (s.start_ms - mid) : (mid > s.end_ms ? (mid - s.end_ms) : 0);
        if (dist < best_dist || (dist == best_dist && s.speaker_id < best_id)) {
            best_dist = dist;
            best_id = s.speaker_id;
        }
    }
    return best_dist <= kNearestToleranceMs ? best_id : 0;
}

// Finds the speaker with maximum temporal overlap for [start_ms, end_ms]; falls back to nearest span within tolerance.
int assign_interval_speaker(int64_t start_ms, int64_t end_ms, const std::vector<SpeakerSpan>& spans) {
    if (spans.empty()) return 0;
    const int64_t lo = start_ms;
    const int64_t hi = end_ms > start_ms ? end_ms : start_ms + 1;
    if (const int id = best_overlapping_speaker(lo, hi, spans); id > 0) return id;
    return nearest_speaker(lo + (hi - lo) / 2, spans);
}

std::string join_words(const std::vector<Word>& words) {
    std::string out;
    for (const Word& w : words) {
        if (w.text.empty()) continue;
        if (!out.empty() && w.text.front() != ' ' && out.back() != ' ') out.push_back(' ');
        out += w.text;
    }
    while (!out.empty() && out.front() == ' ') out.erase(out.begin());
    return out;
}

std::vector<Segment> split_words_into_turns(const std::vector<Word>& words) {
    std::vector<Segment> turns;
    for (const Word& w : words) {
        if (turns.empty() || turns.back().speaker != w.speaker) {
            Segment seg;
            seg.start_ms = w.start_ms;
            seg.end_ms = w.end_ms;
            seg.speaker = w.speaker;
            seg.words.push_back(w);
            turns.push_back(std::move(seg));
        } else {
            Segment& cur = turns.back();
            cur.end_ms = std::max(cur.end_ms, w.end_ms);
            cur.words.push_back(w);
        }
    }
    for (Segment& seg : turns) seg.text = join_words(seg.words);
    return turns;
}

}  // namespace

std::string format_speaker_label(int speaker_id) {
    if (speaker_id <= 0) return {};
    char buf[24];
    std::snprintf(buf, sizeof(buf), "SPEAKER_%02d", speaker_id - 1);
    return buf;
}

void merge_speakers(TranscriptionResult& result, const std::vector<SpeakerSpan>& spans, int max_speakers) {
    const std::vector<SpeakerSpan> active = filter_spans(spans, max_speakers);
    if (active.empty()) return;

    if (!result.words.empty()) {
        std::string last_speaker;
        for (Word& w : result.words) {
            const int spk = assign_interval_speaker(w.start_ms, w.end_ms, active);
            if (spk > 0) {
                w.speaker = format_speaker_label(spk);
                last_speaker = w.speaker;
            } else if (!last_speaker.empty()) {
                w.speaker = last_speaker;
            }
        }
        result.segments = split_words_into_turns(result.words);
        return;
    }

    for (Segment& seg : result.segments) {
        const int spk = assign_interval_speaker(seg.start_ms, seg.end_ms, active);
        if (spk > 0) seg.speaker = format_speaker_label(spk);
    }
}

}  // namespace tona::audio
