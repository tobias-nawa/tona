// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/format.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "third_party/nlohmann/json.hpp"

namespace tona::audio {

namespace {

using nlohmann::json;

double ms_to_sec(int64_t ms) { return std::round(static_cast<double>(ms)) / 1000.0; }

std::string format_timestamp(int64_t ms, char millis_sep) {
    const int64_t clamped = std::max<int64_t>(0, ms);
    const int64_t hours = clamped / 3600000;
    const int64_t minutes = (clamped % 3600000) / 60000;
    const int64_t seconds = (clamped % 60000) / 1000;
    const int64_t millis = clamped % 1000;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld%c%03lld", static_cast<long long>(hours),
                  static_cast<long long>(minutes), static_cast<long long>(seconds), millis_sep,
                  static_cast<long long>(millis));
    return buf;
}

std::vector<Segment> effective_segments(const TranscriptionResult& result) {
    if (!result.segments.empty()) return result.segments;
    if (result.text.empty()) return {};
    Segment single;
    single.text = result.text;
    single.start_ms = 0;
    single.end_ms = static_cast<int64_t>(std::llround(std::max(0.0, result.duration_s) * 1000.0));
    return {single};
}

std::string format_srt(const TranscriptionResult& result) {
    const std::vector<Segment> segs = effective_segments(result);
    std::string out;
    for (size_t i = 0; i < segs.size(); i++) {
        const Segment& s = segs[i];
        out += std::to_string(i + 1) + "\n";
        out += format_timestamp(s.start_ms, ',') + " --> " + format_timestamp(s.end_ms, ',') + "\n";
        if (!s.speaker.empty()) out += "[" + s.speaker + "] ";
        out += s.text + "\n\n";
    }
    return out;
}

std::string format_vtt(const TranscriptionResult& result) {
    const std::vector<Segment> segs = effective_segments(result);
    std::string out = "WEBVTT\n\n";
    for (const Segment& s : segs) {
        out += format_timestamp(s.start_ms, '.') + " --> " + format_timestamp(s.end_ms, '.') + "\n";
        if (!s.speaker.empty()) out += "<v " + s.speaker + ">";
        out += s.text + "\n\n";
    }
    return out;
}

json format_verbose_json(const TranscriptionResult& result, bool include_words, bool include_segments) {
    json out = {{"task", "transcribe"},
                {"language", result.language},
                {"duration", std::round(result.duration_s * 1000.0) / 1000.0},
                {"text", result.text}};
    if (include_segments) {
        json segs = json::array();
        const std::vector<Segment> list = effective_segments(result);
        for (size_t i = 0; i < list.size(); i++) {
            const Segment& s = list[i];
            json entry = {{"id", static_cast<int>(i)},
                          {"start", ms_to_sec(s.start_ms)},
                          {"end", ms_to_sec(s.end_ms)},
                          {"text", s.text}};
            if (!s.speaker.empty()) entry["speaker"] = s.speaker;
            segs.push_back(std::move(entry));
        }
        out["segments"] = std::move(segs);
    }
    if (include_words) {
        json words = json::array();
        for (const Word& w : result.words) {
            json entry = {{"word", w.text}, {"start", ms_to_sec(w.start_ms)}, {"end", ms_to_sec(w.end_ms)}};
            if (!w.speaker.empty()) entry["speaker"] = w.speaker;
            words.push_back(std::move(entry));
        }
        out["words"] = std::move(words);
    }
    return out;
}

}  // namespace

std::optional<ResponseFormat> parse_response_format(std::string_view value) {
    if (value.empty() || value == "json") return ResponseFormat::Json;
    if (value == "text") return ResponseFormat::Text;
    if (value == "verbose_json") return ResponseFormat::VerboseJson;
    if (value == "srt") return ResponseFormat::Srt;
    if (value == "vtt") return ResponseFormat::Vtt;
    return std::nullopt;
}

FormattedOutput format_transcription(const TranscriptionResult& result, ResponseFormat format, bool include_words,
                                     bool include_segments) {
    if (format == ResponseFormat::Text) return {result.text + "\n", "text/plain; charset=utf-8"};
    if (format == ResponseFormat::Srt) return {format_srt(result), "application/x-subrip; charset=utf-8"};
    if (format == ResponseFormat::Vtt) return {format_vtt(result), "text/vtt; charset=utf-8"};
    if (format == ResponseFormat::VerboseJson) {
        const json j = format_verbose_json(result, include_words, include_segments);
        return {j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json"};
    }
    const json j = {{"text", result.text}};
    return {j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json"};
}

}  // namespace tona::audio
