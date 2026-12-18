// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for OpenAI /v1/audio/transcriptions output formatters (json, text, verbose_json, srt, vtt).
#include "media/audio/format.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

using namespace tona::audio;
using nlohmann::json;

namespace {

TranscriptionResult sample_result() {
    TranscriptionResult r;
    r.text = "Hello world. Second turn.";
    r.language = "en";
    r.duration_s = 3661.25;
    r.segments = {
        {"Hello world.", 500, 1750, "SPEAKER_00", {}},
        {"Second turn.", 3660000, 3661250, "SPEAKER_01", {}},
    };
    r.words = {
        {"Hello", 500, 900, "SPEAKER_00"},
        {"world.", 950, 1750, "SPEAKER_00"},
    };
    return r;
}

void test_parse_format() {
    EXPECT(parse_response_format("") == ResponseFormat::Json);
    EXPECT(parse_response_format("json") == ResponseFormat::Json);
    EXPECT(parse_response_format("text") == ResponseFormat::Text);
    EXPECT(parse_response_format("verbose_json") == ResponseFormat::VerboseJson);
    EXPECT(parse_response_format("srt") == ResponseFormat::Srt);
    EXPECT(parse_response_format("vtt") == ResponseFormat::Vtt);
    EXPECT(!parse_response_format("xml").has_value());
}

void test_json_and_text() {
    const TranscriptionResult r = sample_result();
    const auto jf = format_transcription(r, ResponseFormat::Json);
    EXPECT(jf.content_type == "application/json");
    const json jj = json::parse(jf.body);
    EXPECT(jj["text"] == r.text);
    EXPECT(jj["segments"].size() == 2);
    EXPECT(jj["segments"][1]["speaker"] == "SPEAKER_01");
    EXPECT(jj["segments"][1]["start"] == 3660.0);
    EXPECT(jj["segments"][1]["end"] == 3661.25);
    EXPECT(jj["segments"][1]["text"] == "Second turn.");

    const auto tf = format_transcription(r, ResponseFormat::Text);
    EXPECT(tf.content_type == "text/plain; charset=utf-8");
    EXPECT(tf.body == "[SPEAKER_00] Hello world.\n[SPEAKER_01] Second turn.\n");

    // Without speaker labels both formats are unchanged.
    TranscriptionResult plain = r;
    for (Segment& s : plain.segments) s.speaker.clear();
    EXPECT(format_transcription(plain, ResponseFormat::Text).body == "Hello world. Second turn.\n");
    EXPECT(format_transcription(plain, ResponseFormat::Json).body == "{\"text\":\"Hello world. Second turn.\"}");
}

void test_verbose_json() {
    const TranscriptionResult r = sample_result();
    const auto vf = format_transcription(r, ResponseFormat::VerboseJson, true, true);
    EXPECT(vf.content_type == "application/json");
    const json j = json::parse(vf.body);
    EXPECT(j["task"] == "transcribe");
    EXPECT(j["language"] == "en");
    EXPECT(j["duration"] == 3661.25);
    EXPECT(j["text"] == r.text);
    EXPECT(j["segments"].size() == 2);
    EXPECT(j["segments"][0]["speaker"] == "SPEAKER_00");
    EXPECT(j["segments"][0]["start"] == 0.5);
    EXPECT(j["segments"][1]["speaker"] == "SPEAKER_01");
    EXPECT(j["words"].size() == 2);
    EXPECT(j["words"][0]["word"] == "Hello");
    EXPECT(j["words"][0]["speaker"] == "SPEAKER_00");
}

void test_srt_and_vtt() {
    const TranscriptionResult r = sample_result();
    const auto srt = format_transcription(r, ResponseFormat::Srt);
    EXPECT(srt.content_type == "application/x-subrip; charset=utf-8");
    EXPECT(srt.body.contains("1\n00:00:00,500 --> 00:00:01,750\n[SPEAKER_00] Hello world.\n\n"));
    EXPECT(srt.body.contains("2\n01:01:00,000 --> 01:01:01,250\n[SPEAKER_01] Second turn.\n\n"));

    const auto vtt = format_transcription(r, ResponseFormat::Vtt);
    EXPECT(vtt.content_type == "text/vtt; charset=utf-8");
    EXPECT(vtt.body.starts_with("WEBVTT\n\n"));
    EXPECT(vtt.body.contains("00:00:00.500 --> 00:00:01.750\n<v SPEAKER_00>Hello world.\n\n"));
    EXPECT(vtt.body.contains("01:01:00.000 --> 01:01:01.250\n<v SPEAKER_01>Second turn.\n\n"));

    // Fallback when segments is empty
    TranscriptionResult bare;
    bare.text = "Plain clip";
    bare.duration_s = 2.5;
    const auto bare_srt = format_transcription(bare, ResponseFormat::Srt);
    EXPECT(bare_srt.body.contains("00:00:00,000 --> 00:00:02,500\nPlain clip\n\n"));
}

}  // namespace

int main() {
    return tona::test::run("test_audio_format", [] {
        test_parse_format();
        test_json_and_text();
        test_verbose_json();
        test_srt_and_vtt();
    });
}
