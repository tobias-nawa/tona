// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Speech without words after the first pass: run finding, coverage check, and the second decoding pass (no model).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "models/audio/cohere_v2/coverage.h"

namespace {

using namespace tona::models::audio;
using namespace tona::models::audio::cohere_v2;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

constexpr int kRate = 16000;

// Tone bursts [from_s, to_s) on a quiet floor, standing in for sentences.
std::vector<float> signal_with_bursts(double total_s, const std::vector<std::pair<double, double>>& bursts) {
    std::vector<float> pcm(static_cast<size_t>(total_s * kRate), 0.0005f);
    for (const auto& [from, to] : bursts) {
        for (size_t i = static_cast<size_t>(from * kRate); i < static_cast<size_t>(to * kRate); ++i) {
            pcm[i] = 0.3f * std::sin(0.05f * static_cast<float>(i));
        }
    }
    return pcm;
}

bool recover(const std::vector<float>& pcm, const DecodeSpanFn& decode, std::vector<AudioWord>& words,
             std::vector<std::string>& notes, std::vector<RecoveredPart>& parts) {
    Recovery out;
    const bool changed = recover_uncovered_speech({pcm.data(), pcm.size(), ChunkerConfig{kRate, 35.0f, 5.0f, 1600},
                                                   find_speech_runs(pcm.data(), pcm.size(), kRate)},
                                                  decode, words, out);
    notes = out.notes;
    parts = out.parts;
    return changed;
}

AudioWord word(const char* text, int64_t start_ms, int64_t end_ms) { return AudioWord{text, start_ms, end_ms}; }

// A word every 0.5 s from `from_ms` up to `to_ms`, as in running speech.
std::vector<AudioWord> words_over(int64_t from_ms, int64_t to_ms) {
    std::vector<AudioWord> out;
    for (int64_t t = from_ms; t < to_ms; t += 500) out.push_back(word("w", t, t + 400));
    return out;
}

std::vector<AudioWord> joined(std::vector<AudioWord> a, const std::vector<AudioWord>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

void test_runs_split_at_pauses_only() {
    // A 0.2 s pause stays inside one run; a 0.5 s pause splits.
    const auto pcm = signal_with_bursts(6.0, {{0.5, 2.0}, {2.2, 3.0}, {3.5, 5.0}});
    const auto runs = find_speech_runs(pcm.data(), pcm.size(), kRate);
    check(runs.size() == 2, "a pause of 0.2 s keeps one run, a pause of 0.5 s splits");
    if (runs.size() == 2) {
        check(std::abs(static_cast<double>(runs[0].start) / kRate - 0.5) < 0.05, "first run starts at 0.5 s");
        check(std::abs(static_cast<double>(runs[1].end) / kRate - 5.0) < 0.05, "second run ends at 5.0 s");
    }
    const std::vector<float> silence(size_t{kRate} * 3, 0.0f);
    check(find_speech_runs(silence.data(), silence.size(), kRate).empty(), "digital silence has no speech");
}

void test_uncovered_runs() {
    const auto pcm = signal_with_bursts(14.0, {{0.5, 5.0}, {5.6, 8.0}, {9.0, 13.0}});
    const auto runs = find_speech_runs(pcm.data(), pcm.size(), kRate);
    check(runs.size() == 3, "three bursts, three runs");
    // Words over the first run; the last one is stretched over the rest, as the alignment does.
    auto words = words_over(600, 4400);
    words.push_back(word("b", 4500, 12000));
    const auto todo = find_uncovered_runs(runs, words, kRate);
    check(todo.size() == 1, "what the stretched word does not account for forms one uncovered group");
    if (!todo.empty()) {
        check(std::abs(static_cast<double>(todo[0].start) / kRate - 6.8) < 0.1,
              "the group starts 2.3 s after the stretched word");
        check(std::abs(static_cast<double>(todo[0].end) / kRate - 13.0) < 0.05, "uncovered group ends at 13.0 s");
    }
    const auto all = joined(joined(words_over(600, 4900), words_over(5700, 7900)), words_over(9100, 12900));
    check(find_uncovered_runs(runs, all, kRate).empty(), "nothing is uncovered when words run through every run");
    const auto middle = joined(words_over(600, 4900), words_over(9100, 12900));
    const auto found = find_uncovered_runs(runs, middle, kRate);
    check(found.size() == 1 && std::abs(static_cast<double>(found[0].start) / kRate - 5.6) < 0.05,
          "a middle run without words is found");
}

void test_recover_second_language() {
    const auto pcm = signal_with_bursts(14.0, {{0.5, 5.0}, {6.5, 13.0}});
    auto words = words_over(600, 4900);
    words.back().end_ms = 9000;  // stretched over the speech that follows
    const size_t first_count = words.size();
    std::vector<std::string> notes;
    std::vector<RecoveredPart> parts;
    int calls = 0;
    const DecodeSpanFn decode = [&](const ChunkSpan& span, ChunkResult& out) {
        ++calls;
        out.words = words_over(static_cast<int64_t>(span.start) * 1000 / kRate + 100,
                               static_cast<int64_t>(span.end) * 1000 / kRate - 100);
        out.text = "Hello again";
        return true;
    };
    const bool changed = recover(pcm, decode, words, notes, parts);
    check(changed && calls == 1, "the second pass runs once and changes the words");
    check(words.size() > first_count + 2 && words[first_count].start_ms >= 6400, "new words follow the old ones");
    check(words[first_count - 1].end_ms <= words[first_count].start_ms,
          "the stretched last word ends where the new speech starts");
    check(notes.empty(), "no note when the second pass gives text");
}

void test_recover_gives_a_note_when_nothing_comes_back() {
    const auto pcm = signal_with_bursts(14.0, {{0.5, 5.0}, {6.0, 13.0}});
    auto words = words_over(600, 4900);
    const size_t first_count = words.size();
    std::vector<std::string> notes;
    std::vector<RecoveredPart> parts;
    const DecodeSpanFn nothing = [](const ChunkSpan&, ChunkResult&) { return false; };
    const bool changed = recover(pcm, nothing, words, notes, parts);
    check(!changed && words.size() == first_count, "the words stay as they were");
    check(notes.size() == 1 && notes[0].starts_with("no text came back for 7.") && notes[0].contains("at 6.0 s"),
          "one note names the length and the start of the lost speech");

    std::vector<AudioWord> none;
    std::vector<std::string> quiet_notes;
    recover(pcm, nothing, none, quiet_notes, parts);
    check(quiet_notes.empty(), "no second pass when the first pass gave no words at all");
}

void test_level_follows_the_noise_floor() {
    // The same bursts over a floor 40 times louder still give two runs; steady noise alone gives none.
    const auto quiet = signal_with_bursts(6.0, {{0.5, 2.0}, {3.5, 5.0}});
    auto noisy = quiet;
    for (size_t i = 0; i < noisy.size(); ++i) noisy[i] += 0.02f * std::sin(1.3f * static_cast<float>(i));
    check(find_speech_runs(noisy.data(), noisy.size(), kRate).size() == 2, "bursts stand out of a louder floor");
    std::vector<float> noise(size_t{kRate} * 5);
    for (size_t i = 0; i < noise.size(); ++i) noise[i] = 0.05f * std::sin(1.3f * static_cast<float>(i));
    check(find_speech_runs(noise.data(), noise.size(), kRate).empty(), "steady noise has no speech");
}

void test_joined_sentence_stays_one_span() {
    // Run 2 has no words, run 3 (0.6 s later) has: one sentence split by a pause is decoded once, as one span.
    const auto pcm = signal_with_bursts(16.0, {{0.5, 4.0}, {6.0, 9.0}, {9.6, 12.0}});
    const auto first = joined(words_over(600, 3900), words_over(9700, 11900));
    auto words = first;
    std::vector<std::string> notes;
    std::vector<RecoveredPart> parts;
    int calls = 0;
    const DecodeSpanFn decode = [&](const ChunkSpan&, ChunkResult& out) {
        ++calls;
        out.words = words_over(6250, 11900);
        out.text = "One sentence. end.";
        return true;
    };
    check(recover(pcm, decode, words, notes, parts) && calls == 2, "the piece alone, then the joined span");
    check(parts.size() == 1 && parts[0].text == "One sentence. end.", "one part with the text as decoded");
    check(std::ranges::none_of(words, [](const AudioWord& w) { return w.start_ms == 9700; }),
          "the first-pass words inside the span are replaced");

    // The joined decode loses the covered run: it is dropped and the uncovered run is decoded alone.
    words = first;
    parts.clear();
    calls = 0;
    const DecodeSpanFn only_first = [&](const ChunkSpan&, ChunkResult& out) {
        ++calls;
        out.words = words_over(6250, 8900);
        out.text = "One";
        return true;
    };
    recover(pcm, only_first, words, notes, parts);
    check(calls == 2 && std::ranges::any_of(words, [](const AudioWord& w) { return w.start_ms == 9700; }),
          "a joined decode that loses a run is dropped and the first-pass words stay");
}

void test_splice_keeps_the_first_pass_text() {
    // Punctuation and hyphens that a join of the words would change stay as the first pass wrote them.
    const std::string text = "Die Romantik, kulturell-deterministisch: schoepfte.  Und dann ende";
    const std::vector<AudioWord> first = {word("Die", 0, 300),
                                          word("Romantik,", 300, 900),
                                          word("kulturell-deterministisch:", 900, 1900),
                                          word("schoepfte.", 1900, 2600),
                                          word("Und", 8000, 8200),
                                          word("dann", 8200, 8400),
                                          word("ende", 8400, 8800)};
    const std::vector<RecoveredPart> after = {{3000, 6000, "Hello, again.", {word("Hello,", 3100, 3500)}}};
    std::vector<AudioWord> merged = first;
    merged.push_back(word("Hello,", 3100, 3500));
    check(splice_recovered_text(text, first, after, false, merged) ==
              "Die Romantik, kulturell-deterministisch: schoepfte.  Hello, again. Und dann ende",
          "a part is inserted between the tokens and nothing else changes");

    const std::vector<RecoveredPart> end = {{9000, 12000, "Tail.", {}}};
    check(splice_recovered_text(text, first, end, false, merged) == text + " Tail.",
          "a part after the last word is appended");
    const std::vector<RecoveredPart> start = {{-100, 0, "Intro.", {}}, {7900, 8700, "Mid.", {}}};
    check(splice_recovered_text(text, first, start, false, merged) ==
              "Intro. Die Romantik, kulturell-deterministisch: schoepfte.  Mid.",
          "a part replaces the words that start inside its range");
    check(splice_recovered_text("one two", first, after, false, merged) ==
              "Die Romantik, kulturell-deterministisch: "
              "schoepfte. Und dann ende Hello,",
          "a text that does not match the words falls back to the joined words");
}

}  // namespace

int main() {
    test_runs_split_at_pauses_only();
    test_uncovered_runs();
    test_recover_second_language();
    test_recover_gives_a_note_when_nothing_comes_back();
    test_level_follows_the_noise_floor();
    test_joined_sentence_stays_one_span();
    test_splice_keeps_the_first_pass_text();
    if (g_failures == 0) std::printf("ok\n");
    return g_failures == 0 ? 0 : 1;
}
