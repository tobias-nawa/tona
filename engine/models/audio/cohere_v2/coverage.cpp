// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/cohere_v2/coverage.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>

namespace tona::models::audio::cohere_v2 {

namespace {

// 20 ms is the frame length of common energy-based voice activity detectors (10 to 30 ms); it is long enough to
// average over a voiced pitch period and short enough to keep word edges.
constexpr double kWindowS = 0.02;
// A window is speech when it is 12 dB (factor 4 in amplitude) above the noise floor around it, the lower end of the
// 10 to 15 dB that energy detectors need to tell speech from steady noise. The floor is the 10th percentile of the
// window levels in a 1 s block, and the median of that over the block and two blocks on each side: it follows the
// recording (also one joined from clips with different noise) and one odd block does not move it.
constexpr double kFloorPercentile = 0.10;
constexpr size_t kBlockWindows = 50;  // 1 s
constexpr size_t kFloorReach = 2;     // blocks on each side
constexpr double kAboveFloor = 4.0;
// A recording whose quiet windows (10th percentile) are within 6 dB of the loud ones (95th) has no speech dynamics:
// steady noise or a tone, not speech with its pauses.
constexpr double kMinDynamics = 2.0;
// The floor term never lifts the threshold above 20 dB under the loud parts, which would cut weak words in a
// recording that has no quiet windows near a block.
constexpr double kMaxThreshold = 0.1;  // 10^(-20 / 20)
// Nothing more than 35 dB under the loud parts (95th percentile) counts as speech: the level range of speech from loud
// vowels to quiet consonants is about 30 dB, whatever the recording. It also covers a floor of 0 (digital silence), and
// the part of a recording that is quieter than the rest.
constexpr double kLoudPercentile = 0.95;
constexpr double kBelowLoud = 0.0178;  // 10^(-35 / 20)
// Pauses inside a sentence rarely exceed 0.3 s; a longer pause starts a new run. Only the granularity of the check
// depends on it, not the transcript.
constexpr double kBridgePauseS = 0.3;
// A run shorter than a word (clicks, breaths).
constexpr double kMinRunS = 0.2;
// Shorter speech is at most two words at a normal rate; decoding it alone invites made-up text.
constexpr double kMinUncoveredS = 1.0;
// One encoder frame is 80 ms; the start of a word from the alignment can be off by a few frames.
constexpr double kStartSlackS = 0.3;
// A word counts as speech for at most this long after its start: the alignment can stretch the last word of one
// language over the speech that follows (seen at 3.3 s for a 0.6 s word); the longest real words, such as
// "kulturell-deterministisches" in slow speech, take about 1.7 s.
constexpr double kMaxWordS = 2.0;
// Context for the onset of the first word when a span is cut out of the recording.
constexpr double kPadS = 0.2;
// A covered run this close to an uncovered group is taken to be the same sentence (the pauses inside a sentence
// are below this, between sentences it is usually above).
constexpr double kJoinGapS = 1.0;
// Bounds the extra decoding per recording.
constexpr size_t kMaxRecoverSpans = 16;

double ms_of(size_t sample, int sample_rate) { return static_cast<double>(sample) * 1000.0 / sample_rate; }

size_t samples_of(double seconds, int sample_rate) { return static_cast<size_t>(std::llround(seconds * sample_rate)); }

std::vector<double> window_levels(const float* pcm, size_t n, size_t win) {
    std::vector<double> levels;
    levels.reserve(n / win + 1);
    for (size_t i = 0; i < n; i += win) {
        const size_t end = std::min(n, i + win);
        double e = 0.0;
        for (size_t j = i; j < end; ++j) e += static_cast<double>(pcm[j]) * static_cast<double>(pcm[j]);
        levels.push_back(std::sqrt(e / static_cast<double>(end - i)));
    }
    return levels;
}

double percentile(std::vector<double> v, double p) {
    const size_t k = std::min(v.size() - 1, static_cast<size_t>(static_cast<double>(v.size()) * p));
    std::nth_element(v.begin(), v.begin() + static_cast<ptrdiff_t>(k), v.end());
    return v[k];
}

// Noise floor of each block of kBlockWindows windows (see kAboveFloor).
std::vector<double> local_floors(const std::vector<double>& levels) {
    std::vector<double> block_floor;
    for (size_t i = 0; i < levels.size(); i += kBlockWindows) {
        const auto b = levels.begin() + static_cast<ptrdiff_t>(i);
        const auto e = levels.begin() + static_cast<ptrdiff_t>(std::min(levels.size(), i + kBlockWindows));
        block_floor.push_back(percentile(std::vector<double>(b, e), kFloorPercentile));
    }
    std::vector<double> out(block_floor.size());
    for (size_t i = 0; i < out.size(); ++i) {
        const size_t lo = i > kFloorReach ? i - kFloorReach : 0;
        const size_t hi = std::min(out.size(), i + kFloorReach + 1);
        out[i] = percentile(std::vector<double>(block_floor.begin() + static_cast<ptrdiff_t>(lo),
                                                block_floor.begin() + static_cast<ptrdiff_t>(hi)),
                            0.5);
    }
    return out;
}

// The parts of a run, at least kMinUncoveredS long, that no word accounts for.
std::vector<SpeechRun> uncovered_pieces(const SpeechRun& run, const std::vector<AudioWord>& words, int sample_rate) {
    const double slack = kStartSlackS * 1000.0;
    std::vector<std::pair<double, double>> mask;
    for (const AudioWord& w : words) {
        const double lo = static_cast<double>(w.start_ms) - slack;
        const double hi = std::min(static_cast<double>(w.end_ms), static_cast<double>(w.start_ms) + kMaxWordS * 1000.0);
        mask.emplace_back(lo, hi + slack);
    }
    std::ranges::sort(mask);
    const size_t min_len = samples_of(kMinUncoveredS, sample_rate);
    std::vector<SpeechRun> out;
    size_t pos = run.start;
    const auto flush = [&](size_t end) {
        if (end > pos && end - pos >= min_len) out.push_back({pos, end});
    };
    for (const auto& [lo, hi] : mask) {
        if (hi <= ms_of(pos, sample_rate)) continue;
        if (lo >= ms_of(run.end, sample_rate)) break;
        flush(std::min(run.end, samples_of(std::max(0.0, lo) / 1000.0, sample_rate)));
        pos = std::max(pos, std::min(run.end, samples_of(hi / 1000.0, sample_rate)));
    }
    flush(run.end);
    return out;
}

bool covered(const SpeechRun& run, const std::vector<AudioWord>& words, int sample_rate) {
    return uncovered_pieces(run, words, sample_rate).empty();
}

struct Group {
    SpeechRun with_neighbors;  // the group, the runs without words next to it, and one covered run on each side
    SpeechRun alone;           // the group and the runs without words next to it
    SpeechRun uncovered;       // the part that has words in no run
};

bool has_word(const SpeechRun& run, const std::vector<AudioWord>& words, int sample_rate) {
    const double lo = ms_of(run.start, sample_rate) - kStartSlackS * 1000.0;
    const double hi = ms_of(run.end, sample_rate);
    return std::ranges::any_of(words, [&](const AudioWord& w) {
        return static_cast<double>(w.start_ms) >= lo && static_cast<double>(w.start_ms) <= hi;
    });
}

// The piece lies inside one run that has words elsewhere: a breath or the tail of the speech, not a part that is
// missing.
bool inside_spoken_run(const std::vector<SpeechRun>& runs, const SpeechRun& piece, const std::vector<AudioWord>& words,
                       int sample_rate) {
    return std::ranges::any_of(runs, [&](const SpeechRun& r) {
        return r.start <= piece.start && piece.end <= r.end && has_word(r, words, sample_rate);
    });
}

bool close_to(const SpeechRun& span, const SpeechRun& r, size_t gap) {
    return r.start <= span.end + gap && r.end + gap >= span.start;
}

// Runs that are close (below kJoinGapS) belong to one sentence; a run that the first pass gave words is taken in
// only when the whole span, with its result checked, holds one language.
std::vector<Group> join_neighbors(const std::vector<SpeechRun>& runs, const std::vector<SpeechRun>& groups,
                                  const std::vector<AudioWord>& words, int sample_rate, size_t max_span) {
    const size_t gap = samples_of(kJoinGapS, sample_rate);
    std::vector<Group> out;
    for (const SpeechRun& g : groups) {
        Group grp{g, g, g};
        for (bool changed = true; changed;) {
            changed = false;
            for (const SpeechRun& r : runs) {
                if (has_word(r, words, sample_rate) || !close_to(grp.alone, r, gap)) continue;
                const SpeechRun next{std::min(grp.alone.start, r.start), std::max(grp.alone.end, r.end)};
                changed = changed || next.start != grp.alone.start || next.end != grp.alone.end;
                grp.alone = next;
            }
        }
        // Covered runs follow one after the other while the pauses stay short, up to one clip: a sentence goes on past
        // the first covered run.
        grp.with_neighbors = grp.alone;
        for (bool changed = true; changed;) {
            changed = false;
            for (const SpeechRun& r : runs) {
                SpeechRun next{std::min(grp.with_neighbors.start, r.start), std::max(grp.with_neighbors.end, r.end)};
                if (!close_to(grp.with_neighbors, r, gap) || next.end - next.start > max_span ||
                    (next.start == grp.with_neighbors.start && next.end == grp.with_neighbors.end)) {
                    continue;
                }
                grp.with_neighbors = next;
                changed = true;
            }
        }
        out.push_back(grp);
    }
    return out;
}

struct Decoded {
    std::string text;
    std::vector<AudioWord> words;
};

bool decode_range(const SpeechInput& in, const DecodeSpanFn& decode, size_t from, size_t to, Decoded& out) {
    const float* pcm = in.pcm16k;
    const size_t n = in.n_samples;
    const ChunkerConfig& cfg = in.cfg;
    const size_t pad = samples_of(kPadS, cfg.sample_rate);
    const size_t lo = from > pad ? from - pad : 0;
    const size_t hi = std::min(n, to + pad);
    for (ChunkSpan span : plan_energy_chunks(pcm + lo, hi - lo, cfg)) {
        span.start += lo;
        span.end += lo;
        if (span.cut_sample > 0) span.cut_sample += lo;
        ChunkResult cr;
        if (!decode(span, cr) || cr.words.empty()) continue;
        if (!out.text.empty()) out.text += ' ';
        out.text += cr.text;
        out.words.insert(out.words.end(), cr.words.begin(), cr.words.end());
    }
    return !out.words.empty();
}

bool every_run_has_words(const std::vector<SpeechRun>& runs, const SpeechRun& span, const std::vector<AudioWord>& words,
                         int sample_rate) {
    return std::ranges::all_of(runs, [&](const SpeechRun& r) {
        return r.start < span.start || r.end > span.end || covered(r, words, sample_rate);
    });
}

std::vector<std::pair<size_t, size_t>> token_ranges(const std::string& text) {
    std::vector<std::pair<size_t, size_t>> out;
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
        const size_t b = i;
        while (i < text.size() && !std::isspace(static_cast<unsigned char>(text[i]))) ++i;
        if (i > b) out.emplace_back(b, i);
    }
    return out;
}

size_t words_before(const std::vector<AudioWord>& words, int64_t ms) {
    return static_cast<size_t>(std::ranges::count_if(words, [&](const AudioWord& w) { return w.start_ms < ms; }));
}

}  // namespace

std::vector<SpeechRun> find_speech_runs(const float* pcm16k, size_t n_samples, int sample_rate) {
    std::vector<SpeechRun> runs;
    if (!pcm16k || n_samples == 0 || sample_rate <= 0) return runs;
    const size_t win = std::max<size_t>(1, samples_of(kWindowS, sample_rate));
    const std::vector<double> levels = window_levels(pcm16k, n_samples, win);

    const std::vector<double> floors = local_floors(levels);
    const double loud = percentile(levels, kLoudPercentile);
    const double min_level = loud * kBelowLoud;
    if (!(loud > 0.0) || percentile(levels, kFloorPercentile) * kMinDynamics >= loud) return runs;

    const size_t bridge = std::max<size_t>(1, static_cast<size_t>(std::llround(kBridgePauseS / kWindowS)));
    size_t quiet = 0;
    bool open = false;
    size_t run_start = 0;
    size_t last_active = 0;
    const auto close = [&] {
        const size_t end = std::min(n_samples, (last_active + 1) * win);
        if (end - run_start >= samples_of(kMinRunS, sample_rate)) runs.push_back({run_start, end});
        open = false;
    };
    for (size_t i = 0; i < levels.size(); ++i) {
        if (levels[i] > std::clamp(floors[i / kBlockWindows] * kAboveFloor, min_level, loud * kMaxThreshold)) {
            if (!open) run_start = i * win;
            open = true;
            last_active = i;
            quiet = 0;
        } else if (open && ++quiet >= bridge) {
            close();
        }
    }
    if (open) close();
    return runs;
}

std::vector<SpeechRun> find_uncovered_runs(const std::vector<SpeechRun>& runs, const std::vector<AudioWord>& words,
                                           int sample_rate) {
    std::vector<SpeechRun> out;
    bool extend = false;  // the previous run ended in an uncovered piece
    for (const SpeechRun& r : runs) {
        const std::vector<SpeechRun> pieces = uncovered_pieces(r, words, sample_rate);
        if (pieces.empty()) {
            extend = false;
            continue;
        }
        for (const SpeechRun& p : pieces) {
            if (extend && p.start == r.start) {
                out.back().end = p.end;
            } else {
                out.push_back(p);
            }
            extend = p.end == r.end;
        }
    }
    return out;
}

bool recover_uncovered_speech(const SpeechInput& in, const DecodeSpanFn& decode, std::vector<AudioWord>& words,
                              Recovery& out) {
    const ChunkerConfig& cfg = in.cfg;
    const std::vector<SpeechRun>& runs = in.runs;
    std::vector<std::string>& notes = out.notes;
    std::vector<RecoveredPart>& parts = out.parts;
    // Nothing came back at all: the audio may be silence or noise, so there is no sign of lost speech.
    if (words.empty()) return false;
    std::vector<SpeechRun> groups = find_uncovered_runs(runs, words, cfg.sample_rate);
    if (groups.size() > kMaxRecoverSpans) groups.resize(kMaxRecoverSpans);
    const std::vector<Group> todo =
        join_neighbors(runs, groups, words, cfg.sample_rate, samples_of(cfg.max_clip_s, cfg.sample_rate));

    const std::vector<AudioWord> first = words;
    std::vector<AudioWord> kept = first;
    std::vector<AudioWord> added;
    for (const Group& g : todo) {
        Decoded d;
        // The uncovered piece alone first. With no words it gives nothing to join, so the wider decode (the costly one)
        // is skipped; inside a run that has words it is a breath or the tail of the speech and not even a note is due.
        SpeechRun used = g.alone;
        Decoded alone;
        decode_range(in, decode, g.alone.start, g.alone.end, alone);
        if (alone.words.empty() && inside_spoken_run(runs, g.alone, first, cfg.sample_rate)) continue;
        // With the covered neighbors, so that one sentence split by a pause is decoded as one; the result must have
        // words for every run of the span, or the neighbor was in another language and the piece alone is kept.
        const bool wider =
            !alone.words.empty() && (g.with_neighbors.start != g.alone.start || g.with_neighbors.end != g.alone.end);
        if (wider && decode_range(in, decode, g.with_neighbors.start, g.with_neighbors.end, d) &&
            every_run_has_words(runs, g.with_neighbors, d.words, cfg.sample_rate)) {
            used = g.with_neighbors;
        } else {
            d = std::move(alone);
        }
        if (d.words.empty()) {
            char line[96];
            std::snprintf(line, sizeof line, "no text came back for %.1f s of speech at %.1f s",
                          static_cast<double>(used.end - used.start) / cfg.sample_rate,
                          static_cast<double>(used.start) / cfg.sample_rate);
            notes.emplace_back(line);
            continue;
        }
        const auto from = static_cast<int64_t>(ms_of(used.start, cfg.sample_rate) - kStartSlackS * 1000.0);
        const auto to = static_cast<int64_t>(ms_of(used.end, cfg.sample_rate)) + 1;
        std::erase_if(kept, [&](const AudioWord& w) { return w.start_ms >= from && w.start_ms < to; });
        added.insert(added.end(), d.words.begin(), d.words.end());
        parts.push_back({from, to, std::move(d.text), std::move(d.words)});
    }
    if (parts.empty()) return false;
    words = kept;
    words.insert(words.end(), added.begin(), added.end());
    std::ranges::stable_sort(words, [](const AudioWord& a, const AudioWord& b) { return a.start_ms < b.start_ms; });
    // The first pass can stretch the last word of a language over the speech that followed it.
    for (size_t i = 0; i + 1 < words.size(); ++i) {
        words[i].end_ms = std::max(words[i].start_ms, std::min(words[i].end_ms, words[i + 1].start_ms));
    }
    return true;
}

std::string splice_recovered_text(const std::string& text, const std::vector<AudioWord>& first_words,
                                  const std::vector<RecoveredPart>& parts, bool no_space_language,
                                  const std::vector<AudioWord>& merged_words) {
    const auto tokens = token_ranges(text);
    const auto join_all = [&] {
        std::string out;
        for (size_t i = 0; i < merged_words.size(); ++i) {
            if (i > 0 && !no_space_language) out.push_back(' ');
            out += merged_words[i].text;
        }
        return out;
    };
    if (tokens.size() != first_words.size() || no_space_language) return join_all();

    std::vector<const RecoveredPart*> order(parts.size());
    std::ranges::transform(parts, order.begin(), [](const RecoveredPart& p) { return &p; });
    std::ranges::sort(order, [](const auto* a, const auto* b) { return a->from_ms < b->from_ms; });

    std::string out;
    size_t cursor = 0;
    size_t tok = 0;  // tokens of `text` used so far
    for (const RecoveredPart* p : order) {
        const size_t k0 = words_before(first_words, p->from_ms);
        const size_t k1 = std::max(k0, words_before(first_words, p->to_ms));
        const size_t n = tokens.size();
        if (k0 < tok) return join_all();  // parts that overlap: no safe place
        if (k1 > k0) {
            out.append(text, cursor, tokens[k0].first - cursor);
            out += p->text;
            cursor = tokens[k1 - 1].second;
            tok = k1;
        } else if (k0 < n) {
            out.append(text, cursor, tokens[k0].first - cursor);
            out += p->text + " ";
            cursor = tokens[k0].first;
            tok = k0;
        } else {
            out.append(text, cursor, std::string::npos);
            out += (out.empty() ? "" : " ") + p->text;
            cursor = text.size();
            tok = n;
        }
    }
    out.append(text, cursor, std::string::npos);
    return out;
}

}  // namespace tona::models::audio::cohere_v2
