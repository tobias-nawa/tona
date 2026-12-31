// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// End-to-end HTTP unit tests for POST /v1/audio/transcriptions (formats, diarization, auth, error envelopes).
#include <algorithm>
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
    std::vector<std::string> notes;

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
        r.value.notes = notes;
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

    void start(bool with_json_routes = false) {
        port = ctx.svr.bind_to_any_port("127.0.0.1");
        ctx.opt.port = port;
        register_gate(ctx);
        register_status_routes(ctx);
        if (with_json_routes) {
            register_openai_routes(ctx);
            register_anthropic_routes(ctx);
        }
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

void check_bad_model_params(httplib::Client& cli, const std::string& small_wav) {
    // Path traversal / arbitrary local path in model parameter must be rejected with HTTP 400
    for (const char* bad_model : {"/etc/passwd", "../foo", "a..b", "C:\\Windows\\win.ini", "sub/model"}) {
        const auto bad_m = cli.Post(
            "/v1/audio/transcriptions",
            httplib::UploadFormDataItems{{"file", small_wav, "a.wav", "audio/wav"}, {"model", bad_model, "", ""}});
        EXPECT(bad_m && bad_m->status == 400 && json::parse(bad_m->body)["error"]["code"] == "invalid_parameter");
    }
}

void check_bad_audio_containers(httplib::Client& cli) {
    // Corrupted MP3 -> 400 audio_decode_failed; unsupported codec in WebM -> 400 unsupported_audio_format
    const auto bad_mp3 = cli.Post("/v1/audio/transcriptions",
                                  httplib::UploadFormDataItems{{"file", "ID3fake-mp3-bytes", "a.mp3", "audio/mpeg"}});
    EXPECT(bad_mp3 && bad_mp3->status == 400 && json::parse(bad_mp3->body)["error"]["code"] == "audio_decode_failed");
    // A WebM file whose only audio track is Vorbis: a codec Tona reads in OGG but not in WebM.
    const std::string fake_webm(
        "\x1A\x45\xDF\xA3\x80\x18\x53\x80\x67\x97\x16\x54\xAE\x6B\x92\xAE\x90\xD7\x81\x01\x83\x81\x02"
        "\x86\x88"
        "A_VORBIS",
        33);
    const auto bad_webm =
        cli.Post("/v1/audio/transcriptions", httplib::UploadFormDataItems{{"file", fake_webm, "a.webm", "audio/webm"}});
    EXPECT(bad_webm && bad_webm->status == 400 &&
           json::parse(bad_webm->body)["error"]["code"] == "unsupported_audio_format");
}

// A part of the recording that gave no text reaches the caller in every format
void test_notes_reach_the_caller() {
    auto stub = std::make_shared<StubAudioBackend>();
    stub->notes = {"no text came back for 3.2 s of speech at 8.8 s"};
    AudioTestServer ts;
    ts.ctx.audio = std::make_shared<AudioService>(stub);
    ts.start();
    httplib::Client cli("127.0.0.1", ts.port);
    const std::string wav = make_wav_16k(24000);

    const auto vj =
        cli.Post("/v1/audio/transcriptions", httplib::UploadFormDataItems{{"file", wav, "clip.wav", "audio/wav"},
                                                                          {"response_format", "verbose_json", "", ""}});
    EXPECT(vj && vj->status == 200);
    const json body = json::parse(vj->body);
    EXPECT(body["notes"].size() == 1 && body["notes"][0] == "no text came back for 3.2 s of speech at 8.8 s");
    EXPECT(vj->get_header_value("X-Tona-Note") == "no text came back for 3.2 s of speech at 8.8 s");

    const auto txt = cli.Post(
        "/v1/audio/transcriptions",
        httplib::UploadFormDataItems{{"file", wav, "clip.wav", "audio/wav"}, {"response_format", "text", "", ""}});
    EXPECT(txt && txt->status == 200 && !txt->body.contains("no text"));
    EXPECT(txt->get_header_value_count("X-Tona-Note") == 1);

    stub->notes.clear();
    const auto clean =
        cli.Post("/v1/audio/transcriptions", httplib::UploadFormDataItems{{"file", wav, "clip.wav", "audio/wav"},
                                                                          {"response_format", "verbose_json", "", ""}});
    EXPECT(clean && !json::parse(clean->body).contains("notes") && !clean->has_header("X-Tona-Note"));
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
    check_bad_model_params(cli, small_wav);
    check_bad_audio_containers(cli);

    // Missing audio model -> 503 audio_runtime_missing
    const tona::test::TempDir empty_models("routes-audio-empty");
    ServiceConfig missing_cfg;
    missing_cfg.models_dir = empty_models.path().string();
    ts.ctx.audio = std::make_shared<AudioService>(missing_cfg);
    const auto r_503 =
        cli.Post("/v1/audio/transcriptions", httplib::UploadFormDataItems{{"file", small_wav, "a.wav", "audio/wav"}});
    EXPECT(r_503 && r_503->status == 503 && json::parse(r_503->body)["error"]["code"] == "audio_runtime_missing");
}

httplib::Result post_chunked_json(httplib::Client& cli, const char* path, const std::string& payload) {
    size_t sent = 0;
    return cli.Post(
        path,
        [&](size_t, httplib::DataSink& sink) {
            if (sent >= payload.size()) {
                sink.done();
                return true;
            }
            const size_t n = std::min<size_t>(128, payload.size() - sent);
            if (!sink.write(payload.data() + sent, n)) return false;
            sent += n;
            return true;
        },
        "application/json");
}

httplib::Result send_chunked(httplib::Client& cli, const char* method, const char* path, const std::string& payload) {
    httplib::Request req;
    req.method = method;
    req.path = path;
    req.set_header("Content-Type", "application/json");
    req.set_header("Transfer-Encoding", "chunked");
    size_t sent = 0;
    req.content_provider_ = [&](size_t, size_t, httplib::DataSink& sink) {
        if (sent >= payload.size()) {
            sink.done();
            return true;
        }
        const size_t n = std::min<size_t>(4096, payload.size() - sent);
        if (!sink.write(payload.data() + sent, n)) return false;
        sent += n;
        return true;
    };
    req.is_chunked_content_provider_ = true;
    return cli.send(req);
}

// A framed body on a non-POST method would be buffered up to the raised audio payload limit before any handler runs.
void test_framed_body_rejected_off_post() {
    auto stub = std::make_shared<StubAudioBackend>();
    AudioTestServer ts;
    ts.ctx.ready = true;
    ts.ctx.opt.max_audio_bytes = 8192;
    ts.ctx.audio = std::make_shared<AudioService>(stub);
    ts.start(true);
    httplib::Client cli("127.0.0.1", ts.port);
    const std::string body(size_t{64} * 1024, 'a');
    for (const auto& [method, path] : {std::pair{"GET", "/health"}, std::pair{"GET", "/tona/v1/jobs"},
                                       std::pair{"DELETE", "/tona/v1/jobs/x"}, std::pair{"GET", "/status"}}) {
        const auto res = send_chunked(cli, method, path, body);
        EXPECT(res && (res->status == 400 || res->status == 413));
    }
    const auto plain = cli.Get("/health");
    EXPECT(plain && plain->status != 400);
}

void test_json_body_cap_vs_audio() {
    auto stub = std::make_shared<StubAudioBackend>();
    AudioTestServer ts;
    ts.ctx.ready = true;
    ts.ctx.opt.max_json_body_bytes = 256;
    ts.ctx.opt.max_audio_bytes = 8192;
    ts.ctx.audio = std::make_shared<AudioService>(stub);
    ts.start(true);

    httplib::Client cli("127.0.0.1", ts.port);
    // Unparseable JSON larger than max_json_body_bytes must return 413 before json::parse (which would return 400).
    const std::string oversized_bad_json(1024, '{');
    const auto oai_413 = cli.Post("/v1/chat/completions", oversized_bad_json, "application/json");
    EXPECT(oai_413 && oai_413->status == 413 && json::parse(oai_413->body)["error"]["code"] == "payload_too_large");

    const auto ant_413 = cli.Post("/v1/messages", oversized_bad_json, "application/json");
    EXPECT(ant_413 && ant_413->status == 413);

    const auto adm_413 = cli.Post("/admin/switch", oversized_bad_json, "application/json");
    EXPECT(adm_413 && adm_413->status == 413);

    // Chunked transfer encoding (no Content-Length) must also stop and return 413 before parsing.
    const auto chunked_oai = post_chunked_json(cli, "/v1/chat/completions", oversized_bad_json);
    EXPECT(chunked_oai && chunked_oai->status == 413 &&
           json::parse(chunked_oai->body)["error"]["code"] == "payload_too_large");
    const auto chunked_ant = post_chunked_json(cli, "/v1/messages", oversized_bad_json);
    EXPECT(chunked_ant && chunked_ant->status == 413);

    // Small invalid JSON still reaches the route handler (400, not 413).
    const auto small_bad = cli.Post("/admin/switch", "{not json", "application/json");
    EXPECT(small_bad && small_bad->status == 400);

    // Multipart POST to a JSON endpoint is rejected cleanly with 400.
    const auto mp_json =
        cli.Post("/v1/chat/completions", httplib::UploadFormDataItems{{"file", "abc", "a.txt", "text/plain"}});
    EXPECT(mp_json && mp_json->status == 400);

    // Audio route still accepts uploads larger than max_json_body_bytes up to max_audio_bytes.
    const std::string med_wav = make_wav_16k(1000);  // 2044 bytes (> 256 JSON cap, <= 8192 audio cap)
    const auto audio_ok =
        cli.Post("/v1/audio/transcriptions", httplib::UploadFormDataItems{{"file", med_wav, "ok.wav", "audio/wav"}});
    EXPECT(audio_ok && audio_ok->status == 200);

    // Audio upload larger than max_audio_bytes still returns 413.
    const std::string big_wav = make_wav_16k(5000);  // 10044 bytes (> 8192 audio cap)
    const auto audio_413 =
        cli.Post("/v1/audio/transcriptions", httplib::UploadFormDataItems{{"file", big_wav, "big.wav", "audio/wav"}});
    EXPECT(audio_413 && audio_413->status == 413);
}

void test_deep_json_rejected_before_parse() {
    AudioTestServer ts;
    ts.ctx.ready = true;
    ts.ctx.opt.max_json_body_bytes = 16384;
    ts.start(true);

    httplib::Client cli("127.0.0.1", ts.port);
    // 2,000-level nested JSON fits within max_json_body_bytes (4000 B) and must return 400 before
    // nlohmann::json::parse.
    const std::string deep_json = std::string(2000, '[') + std::string(2000, ']');
    const auto oai_400 = cli.Post("/v1/chat/completions", deep_json, "application/json");
    EXPECT(oai_400 && oai_400->status == 400 && oai_400->body.contains("nesting"));
    const auto ant_400 = cli.Post("/v1/messages", deep_json, "application/json");
    EXPECT(ant_400 && ant_400->status == 400 && ant_400->body.contains("nesting"));
}

void test_register_audio_routes_propagates_models_dir() {
    const tona::test::TempDir tmp("routes-audio-models-dir");
    ServerContext ctx;
    ctx.opt.models_dir = tmp.path().string();
    register_audio_routes(ctx);
    EXPECT(ctx.audio != nullptr);
    EXPECT(ctx.audio->config().models_dir == tmp.path().string());
}

void test_count_tokens_null_slot_returns_503() {
    AudioTestServer ts;
    ts.ctx.ready = true;
    // Active slot has null tok and chat (same state as an unloaded or embedding-only slot).
    ts.start(true);

    httplib::Client cli("127.0.0.1", ts.port);
    const std::string body = R"({"model":"default","messages":[{"role":"user","content":"hello"}]})";
    const auto res = cli.Post("/v1/messages/count_tokens", body, "application/json");
    EXPECT(res && res->status == 503);
    const json err = json::parse(res->body);
    EXPECT(err["type"] == "error" && err["error"]["type"] == "overloaded_error");
}

void test_audio_only_server_routes() {
    AudioTestServer ts;
    ts.ctx.audio_only = true;
    ts.ctx.ready = true;
    ts.ctx.config = {{"model", ""}, {"purpose", "audio"}};
    ts.ctx.audio = std::make_shared<AudioService>(std::make_shared<StubAudioBackend>());
    ts.start(false);

    httplib::Client cli("127.0.0.1", ts.port);
    const auto st = cli.Get("/status");
    EXPECT(st && st->status == 200);
    const json sj = json::parse(st->body);
    EXPECT(sj["ready"] == true && sj["model_id"].get<std::string>().empty());

    const auto hl = cli.Get("/health");
    EXPECT(hl && hl->status == 200);
    const json hj = json::parse(hl->body);
    EXPECT(hj["status"] == "ok" && hj["model"].get<std::string>().empty() && hj["n_ctx"] == 0);

    const auto ml = cli.Get("/v1/models");
    EXPECT(ml && ml->status == 200 && json::parse(ml->body)["data"].empty());

    const std::string wav = make_wav_16k(800);
    const auto tr =
        cli.Post("/v1/audio/transcriptions", httplib::UploadFormDataItems{{"file", wav, "clip.wav", "audio/wav"}});
    EXPECT(tr && tr->status == 200 && json::parse(tr->body)["text"] == "Guten Tag. Wie geht es?");
}

}  // namespace

int main() {
    return tona::test::run("test_routes_audio", [] {
        test_formats_and_diarization();
        test_notes_reach_the_caller();
        test_error_envelopes();
        test_json_body_cap_vs_audio();
        test_framed_body_rejected_off_post();
        test_deep_json_rejected_before_parse();
        test_register_audio_routes_propagates_models_dir();
        test_count_tokens_null_slot_returns_503();
        test_audio_only_server_routes();
    });
}
