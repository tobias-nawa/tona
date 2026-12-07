// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// End-to-end HTTP unit tests for POST /v1/audio/transcriptions (formats, diarization, auth, error envelopes).
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "media/audio/service.h"
#include "server/audio/routes_audio.h"
#include "server/server_context.h"
#include "testing/test_support.h"

using namespace tona::server;
using namespace tona::audio;

namespace {

std::string make_wav_16k(size_t n_samples = 1600) {
    const uint32_t data_bytes = static_cast<uint32_t>(n_samples * 2);
    const uint32_t riff_size = 36 + data_bytes;
    std::string s;
    auto u16 = [&](uint16_t v) {
        s.push_back(static_cast<char>(v & 0xFFU));
        s.push_back(static_cast<char>((v >> 8) & 0xFFU));
    };
    auto u32 = [&](uint32_t v) {
        s.push_back(static_cast<char>(v & 0xFFU));
        s.push_back(static_cast<char>((v >> 8) & 0xFFU));
        s.push_back(static_cast<char>((v >> 16) & 0xFFU));
        s.push_back(static_cast<char>((v >> 24) & 0xFFU));
    };
    s += "RIFF";
    u32(riff_size);
    s += "WAVEfmt ";
    u32(16);
    u16(1);
    u16(1);
    u32(16000);
    u32(32000);
    u16(2);
    u16(16);
    s += "data";
    u32(data_bytes);
    s.append(data_bytes, '\0');
    return s;
}

class StubAudioBackend final : public AudioBackend {
public:
    TranscribeRequest last_req;

    AudioResult<TranscriptionResult> transcribe(const std::vector<float>& pcm16k,
                                                const TranscribeRequest& req) override {
        last_req = req;
        AudioResult<TranscriptionResult> r;
        r.value.text = "Guten Tag. Wie geht es?";
        r.value.language = req.language.empty() ? "de" : req.language;
        r.value.duration_s = static_cast<double>(pcm16k.size()) / static_cast<double>(kTargetSampleRate);
        r.value.words = {
            {"Guten", 0, 300, ""},   {"Tag.", 320, 600, ""},  {"Wie", 700, 900, ""},
            {"geht", 910, 1100, ""}, {"es?", 1120, 1400, ""},
        };
        r.value.segments = {{"Guten Tag. Wie geht es?", 0, 1400, "", {}}};
        return r;
    }

    AudioResult<std::vector<SpeakerSpan>> diarize(const std::vector<float>& /*pcm16k*/, int /*max_speakers*/) override {
        AudioResult<std::vector<SpeakerSpan>> r;
        r.value = {{1, 0, 650, 0.96f}, {2, 680, 1450, 0.94f}};
        return r;
    }
};

struct AudioTestServer {
    ServerContext ctx;
    int port = 0;
    std::thread th;

    void start() {
        port = ctx.svr.bind_to_any_port("127.0.0.1");
        ctx.opt.port = port;
        register_gate(ctx);
        register_status_routes(ctx);
        register_audio_routes(ctx);
        th = std::thread([this] { ctx.svr.listen_after_bind(); });
        ctx.svr.wait_until_ready();
    }

    ~AudioTestServer() {
        ctx.svr.stop();
        if (th.joinable()) th.join();
    }
};

void check_diarized_formats(httplib::Client& cli, const httplib::Headers& auth, const std::string& wav) {
    const auto r_vj = cli.Post("/v1/audio/transcriptions", auth,
                               httplib::UploadFormDataItems{{"file", wav, "clip.wav", "audio/wav"},
                                                            {"response_format", "verbose_json", "", ""},
                                                            {"timestamp_granularities[]", "word", "", ""},
                                                            {"timestamp_granularities[]", "segment", "", ""},
                                                            {"diarize", "true", "", ""},
                                                            {"max_speakers", "2", "", ""}});
    EXPECT(r_vj && r_vj->status == 200);
    const json vj = json::parse(r_vj->body);
    EXPECT(vj["language"] == "de");
    EXPECT(vj["segments"].size() == 2);
    EXPECT(vj["segments"][0]["speaker"] == "SPEAKER_00");
    EXPECT(vj["segments"][0]["text"] == "Guten Tag.");
    EXPECT(vj["segments"][1]["speaker"] == "SPEAKER_01");
    EXPECT(vj["segments"][1]["text"] == "Wie geht es?");
    EXPECT(vj["words"].size() == 5);
    EXPECT(vj["words"][0]["speaker"] == "SPEAKER_00");

    const auto r_srt = cli.Post(
        "/v1/audio/transcriptions", auth,
        httplib::UploadFormDataItems{
            {"file", wav, "clip.wav", "audio/wav"}, {"response_format", "srt", "", ""}, {"diarize", "true", "", ""}});
    EXPECT(r_srt && r_srt->status == 200);
    EXPECT(r_srt->body.contains("[SPEAKER_00] Guten Tag."));
    EXPECT(r_srt->body.contains("[SPEAKER_01] Wie geht es?"));

    const auto r_vtt = cli.Post(
        "/v1/audio/transcriptions", auth,
        httplib::UploadFormDataItems{
            {"file", wav, "clip.wav", "audio/wav"}, {"response_format", "vtt", "", ""}, {"diarize", "true", "", ""}});
    EXPECT(r_vtt && r_vtt->status == 200);
    EXPECT(r_vtt->body.starts_with("WEBVTT\n\n"));
    EXPECT(r_vtt->body.contains("<v SPEAKER_00>Guten Tag."));
}

void test_formats_and_diarization() {
    auto stub = std::make_shared<StubAudioBackend>();
    AudioTestServer ts;
    ts.ctx.opt.api_key = "test-audio-key-0123456789";
    ts.ctx.ready = false;  // audio works even while LLM is unloaded or loading
    ts.ctx.audio = std::make_shared<AudioService>(stub);
    ts.start();

    httplib::Client cli("127.0.0.1", ts.port);
    const std::string wav = make_wav_16k(24000);
    const httplib::Headers auth = {{"Authorization", "Bearer " + ts.ctx.opt.api_key}};

    // Auth gate still enforced
    const auto unauth =
        cli.Post("/v1/audio/transcriptions", httplib::UploadFormDataItems{{"file", wav, "clip.wav", "audio/wav"}});
    EXPECT(unauth && unauth->status == 401);

    // Default json format
    const auto r_json = cli.Post("/v1/audio/transcriptions", auth,
                                 httplib::UploadFormDataItems{{"file", wav, "clip.wav", "audio/wav"},
                                                              {"model", "parakeet-ultra", "", ""},
                                                              {"language", "de", "", ""},
                                                              {"prompt", "meeting", "", ""},
                                                              {"temperature", "0.2", "", ""}});
    EXPECT(r_json && r_json->status == 200);
    EXPECT(json::parse(r_json->body)["text"] == "Guten Tag. Wie geht es?");
    EXPECT(stub->last_req.model == "parakeet-ultra");
    EXPECT(stub->last_req.language == "de");
    EXPECT(stub->last_req.prompt == "meeting");

    // text format
    const auto r_text = cli.Post(
        "/v1/audio/transcriptions", auth,
        httplib::UploadFormDataItems{{"file", wav, "clip.wav", "audio/wav"}, {"response_format", "text", "", ""}});
    EXPECT(r_text && r_text->status == 200);
    EXPECT(r_text->body == "Guten Tag. Wie geht es?\n");

    check_diarized_formats(cli, auth, wav);
}

void test_error_envelopes() {
    auto stub = std::make_shared<StubAudioBackend>();
    AudioTestServer ts;
    ts.ctx.opt.max_audio_bytes = 256;  // small limit to test 413 cleanly
    ts.ctx.audio = std::make_shared<AudioService>(stub);
    ts.start();

    httplib::Client cli("127.0.0.1", ts.port);
    const std::string small_wav = make_wav_16k(16);

    // Missing file -> 400
    const auto no_file =
        cli.Post("/v1/audio/transcriptions", httplib::UploadFormDataItems{{"model", "parakeet", "", ""}});
    EXPECT(no_file && no_file->status == 400 && json::parse(no_file->body)["error"]["code"] == "missing_file");

    // Oversized file -> 413
    const auto too_big = cli.Post("/v1/audio/transcriptions",
                                  httplib::UploadFormDataItems{{"file", make_wav_16k(500), "big.wav", "audio/wav"}});
    EXPECT(too_big && too_big->status == 413 && json::parse(too_big->body)["error"]["code"] == "payload_too_large");

    // Invalid response_format, temperature, diarize, max_speakers, granularity -> 400
    const auto bad_fmt = cli.Post(
        "/v1/audio/transcriptions",
        httplib::UploadFormDataItems{{"file", small_wav, "a.wav", "audio/wav"}, {"response_format", "docx", "", ""}});
    EXPECT(bad_fmt && bad_fmt->status == 400);

    const auto bad_temp = cli.Post(
        "/v1/audio/transcriptions",
        httplib::UploadFormDataItems{{"file", small_wav, "a.wav", "audio/wav"}, {"temperature", "2.5", "", ""}});
    EXPECT(bad_temp && bad_temp->status == 400);

    const auto bad_diar =
        cli.Post("/v1/audio/transcriptions",
                 httplib::UploadFormDataItems{{"file", small_wav, "a.wav", "audio/wav"}, {"diarize", "maybe", "", ""}});
    EXPECT(bad_diar && bad_diar->status == 400);

    const auto bad_spk = cli.Post(
        "/v1/audio/transcriptions",
        httplib::UploadFormDataItems{{"file", small_wav, "a.wav", "audio/wav"}, {"max_speakers", "9", "", ""}});
    EXPECT(bad_spk && bad_spk->status == 400);

    const auto bad_gran = cli.Post("/v1/audio/transcriptions",
                                   httplib::UploadFormDataItems{{"file", small_wav, "a.wav", "audio/wav"},
                                                                {"timestamp_granularities[]", "char", "", ""}});
    EXPECT(bad_gran && bad_gran->status == 400);

#ifndef _WIN32
    // Unsupported container without ffmpeg -> 400
    setenv("TONA_FFMPEG_BIN", "none", 1);
    const auto bad_mp3 = cli.Post("/v1/audio/transcriptions",
                                  httplib::UploadFormDataItems{{"file", "ID3fake-mp3-bytes", "a.mp3", "audio/mpeg"}});
    EXPECT(bad_mp3 && bad_mp3->status == 400 &&
           json::parse(bad_mp3->body)["error"]["code"] == "unsupported_audio_format");
    unsetenv("TONA_FFMPEG_BIN");
#endif

    // Missing runtime -> 503 audio_runtime_missing
    ServiceConfig missing_cfg;
    missing_cfg.library_path = "/nonexistent/libtranscribe.so";
    ts.ctx.audio = std::make_shared<AudioService>(missing_cfg);
    const auto r_503 =
        cli.Post("/v1/audio/transcriptions", httplib::UploadFormDataItems{{"file", small_wav, "a.wav", "audio/wav"}});
    EXPECT(r_503 && r_503->status == 503 && json::parse(r_503->body)["error"]["code"] == "audio_runtime_missing");
}

}  // namespace

int main() {
    return tona::test::run("test_routes_audio", [] {
        test_formats_and_diarization();
        test_error_envelopes();
    });
}
