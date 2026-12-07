// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for deterministic word-timestamp overlap speaker diarization merge.
#include "media/audio/diarize_merge.h"
#include "testing/test_support.h"

using namespace tona::audio;

namespace {

void test_speaker_labels() {
    EXPECT(format_speaker_label(0).empty());
    EXPECT(format_speaker_label(-1).empty());
    EXPECT(format_speaker_label(1) == "SPEAKER_00");
    EXPECT(format_speaker_label(2) == "SPEAKER_01");
    EXPECT(format_speaker_label(8) == "SPEAKER_07");
}

void test_word_overlap_and_turn_splitting() {
    TranscriptionResult res;
    res.text = "Hello team Good morning everyone";
    res.words = {
        {"Hello", 100, 450, ""},     {"team", 460, 800, ""},       {"Good", 1100, 1350, ""},
        {"morning", 1360, 1800, ""}, {"everyone", 1850, 2300, ""},
    };
    const std::vector<SpeakerSpan> spans = {
        {1, 0, 900, 0.95f},
        {2, 1000, 2400, 0.92f},
    };
    merge_speakers(res, spans);
    EXPECT(res.words[0].speaker == "SPEAKER_00");
    EXPECT(res.words[1].speaker == "SPEAKER_00");
    EXPECT(res.words[2].speaker == "SPEAKER_01");
    EXPECT(res.words[3].speaker == "SPEAKER_01");
    EXPECT(res.words[4].speaker == "SPEAKER_01");

    EXPECT(res.segments.size() == 2);
    EXPECT(res.segments[0].speaker == "SPEAKER_00");
    EXPECT(res.segments[0].text == "Hello team");
    EXPECT(res.segments[0].start_ms == 100 && res.segments[0].end_ms == 800);
    EXPECT(res.segments[1].speaker == "SPEAKER_01");
    EXPECT(res.segments[1].text == "Good morning everyone");
    EXPECT(res.segments[1].start_ms == 1100 && res.segments[1].end_ms == 2300);
}

void test_overlap_tie_break_and_nearest_fallback() {
    TranscriptionResult res;
    res.words = {
        {"overlap", 400, 600, ""},  // 100 ms with spk 1 [0,500] and 100 ms with spk 2 [500,900] -> spk 1 (earlier)
        {"near", 1100, 1200, ""},   // 200 ms gap from spk 2 [500,900] -> within 500 ms tolerance -> spk 2
        {"far", 5000, 5200, ""},    // >500 ms gap -> inherits previous speaker (spk 2)
    };
    const std::vector<SpeakerSpan> spans = {
        {2, 500, 900, 0.9f},
        {1, 0, 500, 0.9f},
    };
    merge_speakers(res, spans);
    EXPECT(res.words[0].speaker == "SPEAKER_00");
    EXPECT(res.words[1].speaker == "SPEAKER_01");
    EXPECT(res.words[2].speaker == "SPEAKER_01");
    EXPECT(res.segments.size() == 2);
}

void test_max_speakers_cap_and_segment_only_fallback() {
    TranscriptionResult res;
    res.segments = {
        {"First", 0, 1000, "", {}},
        {"Second", 1000, 2000, "", {}},
        {"Brief", 2000, 2100, "", {}},
    };
    const std::vector<SpeakerSpan> spans = {
        {1, 0, 1000, 0.9f},
        {2, 1000, 2000, 0.9f},
        {3, 2000, 2100, 0.9f},  // shortest total duration: dropped when max_speakers = 2
    };
    merge_speakers(res, spans, 2);
    EXPECT(res.segments[0].speaker == "SPEAKER_00");
    EXPECT(res.segments[1].speaker == "SPEAKER_01");
    EXPECT(res.segments[2].speaker == "SPEAKER_01");  // nearest remaining speaker within tolerance

    // Empty spans are a safe no-op
    TranscriptionResult empty_case;
    empty_case.segments = {{"Solo", 0, 500, "", {}}};
    merge_speakers(empty_case, {});
    EXPECT(empty_case.segments[0].speaker.empty());
}

}  // namespace

int main() {
    return tona::test::run("test_audio_diarize", [] {
        test_speaker_labels();
        test_word_overlap_and_turn_splitting();
        test_overlap_tie_break_and_nearest_fallback();
        test_max_speakers_cap_and_segment_only_fallback();
    });
}
