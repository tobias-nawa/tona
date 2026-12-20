// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for `tona transcribe` CLI command (argument parsing, multipart upload, --out, error exit codes).
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "base/io/httplib_include.h"
#include "client/commands/commands.h"
#include "client/commands/transcribe_cmd.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

using namespace tona::client;
namespace fs = std::filesystem;

namespace {

struct RunResult {
    int code = 0;
    std::string out, err;
};

RunResult exec_cmd(const std::vector<std::string>& args, const Env& env) {
    Services svc;
    std::ostringstream out, err;
    Io io;
    io.out = &out;
    io.err = &err;
    const int code = run_command(args, env, svc, io);
    return {code, out.str(), err.str()};
}

void test_usage_and_input_errors() {
    EXPECT(is_command("transcribe"));
    EXPECT(usage_text().contains("tona transcribe"));
    Env env;
    env.port = 1;

    const RunResult help = exec_cmd({"transcribe", "--help"}, env);
    EXPECT(help.code == kExitOk && help.out.contains("usage: tona transcribe"));

    EXPECT(exec_cmd({"transcribe"}, env).code == kExitUsage);
    EXPECT(exec_cmd({"transcribe", "a.wav", "--unknown"}, env).code == kExitUsage);
    EXPECT(exec_cmd({"transcribe", "a.wav", "--format", "docx"}, env).code == kExitUsage);
    EXPECT(exec_cmd({"transcribe", "a.wav", "--max-speakers", "9"}, env).code == kExitUsage);
    EXPECT(exec_cmd({"transcribe", "a.wav", "--model"}, env).code == kExitUsage);
    EXPECT(exec_cmd({"transcribe", "a.wav", "b.wav"}, env).code == kExitUsage);

    const RunResult missing = exec_cmd({"transcribe", "/nonexistent/clip.wav"}, env);
    EXPECT(missing.code == kExitFailed && missing.err.contains("file not found"));
}

// #1503: an option that does not exist is named first, even without its value
void test_unknown_option_before_missing_value() {
    Env env;
    env.port = 1;
    const RunResult r = exec_cmd({"transcribe", "a.wav", "--bogus"}, env);
    EXPECT(r.code == kExitUsage && r.err.contains("unknown option --bogus") && !r.err.contains("missing value"));
    const RunResult m = exec_cmd({"transcribe", "a.wav", "--model"}, env);
    EXPECT(m.code == kExitUsage && m.err.contains("missing value for --model"));
}

// #1503: a mistyped --model lists the installed audio models; --language is held against the model's languages
void test_model_and_language_are_checked() {
    const std::vector<std::string> installed = {"parakeet-ultra", "cohere-transcribe-2.0"};
    AudioChoice c = check_audio_choice("whisper", "", installed);
    EXPECT(c.error.contains("unknown audio model 'whisper'") && c.error.contains("parakeet-ultra") &&
           c.error.contains("cohere-transcribe-2.0"));
    c = check_audio_choice("parakeet-ultr", "", installed);  // a start of the id, as setup takes it
    EXPECT(c.error.empty() && c.model == "parakeet-ultra");
    c = check_audio_choice("anything", "", {});  // nothing installed to compare with: the server answers
    EXPECT(c.error.empty() && c.model == "anything");
    c = check_audio_choice("parakeet-ultra", "xx", installed);
    EXPECT(c.error.contains("--language xx") && c.error.contains("de") && c.error.contains("en"));
    EXPECT(check_audio_choice("parakeet-ultra", "de", installed).error.empty());
    EXPECT(check_audio_choice("parakeet-ultra", "DE-ch", installed).error.empty());  // region and case do not matter
    EXPECT(
        check_audio_choice("", "xx", installed).error.empty());  // the server's default model: no list to compare with
}

struct Capture {
    std::string filename, model, lang, format, diarize, speakers, auth, error_body;
    bool return_error = false;
    std::vector<std::string> notes;  // sent as X-Tona-Note headers

    void handle(const httplib::Request& req, httplib::Response& res) {
        auth = req.get_header_value("Authorization");
        if (return_error) {
            res.status = 503;
            const std::string body =
                error_body.empty()
                    ? nlohmann::json(
                          {{"error", {{"message", "audio runtime not installed"}, {"code", "audio_runtime_missing"}}}})
                          .dump()
                    : error_body;
            res.set_content(body, "application/json");
            return;
        }
        filename = req.form.has_file("file") ? req.form.get_file("file").filename : "";
        model = req.form.has_field("model") ? req.form.get_field("model") : "";
        lang = req.form.has_field("language") ? req.form.get_field("language") : "";
        format = req.form.has_field("response_format") ? req.form.get_field("response_format") : "";
        diarize = req.form.has_field("diarize") ? req.form.get_field("diarize") : "";
        speakers = req.form.has_field("max_speakers") ? req.form.get_field("max_speakers") : "";
        for (const std::string& n : notes) res.set_header("X-Tona-Note", n);
        res.set_content("1\n00:00:00,000 --> 00:00:01,000\n[SPEAKER_00] Hello\n\n", "application/x-subrip");
    }
};

void test_upload_and_server_responses() {
    const tona::test::TempDir tmp("cli-transcribe");
    const fs::path wav_file = tmp.path() / "sample.wav";
    {
        std::ofstream f(wav_file, std::ios::binary);
        static constexpr char kHeader[] = {'R', 'I', 'F', 'F', 0x24, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' '};
        f.write(kHeader, sizeof(kHeader));
    }

    httplib::Server svr;
    Capture cap;
    svr.Post("/v1/audio/transcriptions",
             [&](const httplib::Request& req, httplib::Response& res) { cap.handle(req, res); });

    const int port = svr.bind_to_any_port("127.0.0.1");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    Env env = Env::for_checkout(tmp.path().string());
    env.port = port;
    const std::string url = "http://127.0.0.1:" + std::to_string(port);

    // Stdout output with all flags
    const RunResult ok = exec_cmd({"transcribe", wav_file.string(), "--model", "parakeet-ultra", "--language", "de",
                                   "--format", "srt", "--diarize", "--max-speakers", "3", "--url", url},
                                  env);
    EXPECT(ok.code == kExitOk);
    EXPECT(ok.out.contains("[SPEAKER_00] Hello"));
    EXPECT(cap.filename == "sample.wav");
    EXPECT(cap.model == "parakeet-ultra");
    EXPECT(cap.lang == "de");
    EXPECT(cap.format == "srt");
    EXPECT(cap.diarize == "true");
    EXPECT(cap.speakers == "3");
    EXPECT(!ok.err.contains("note:"));

    // A part of the recording without text is named on stderr; stdout keeps only the transcript
    cap.notes = {"no text came back for 3.2 s of speech at 8.8 s", "no text came back for 1.5 s of speech at 20.0 s"};
    const RunResult noted = exec_cmd({"transcribe", wav_file.string(), "--url", url}, env);
    EXPECT(noted.code == kExitOk && noted.out.contains("Hello") && !noted.out.contains("note:"));
    EXPECT(noted.err.contains("tona transcribe: note: no text came back for 3.2 s of speech at 8.8 s\n"));
    EXPECT(noted.err.contains("tona transcribe: note: no text came back for 1.5 s of speech at 20.0 s\n"));
    cap.notes.clear();

    // --out FILE + verbose_json granularities
    const fs::path out_file = tmp.path() / "transcript.json";
    const RunResult to_file =
        exec_cmd({"transcribe", wav_file.string(), "--format", "verbose_json", "--out", out_file.string()}, env);
    EXPECT(to_file.code == kExitOk);
    EXPECT(to_file.out.empty());
    std::ifstream in(out_file);
    const std::string saved((std::istreambuf_iterator<char>(in)), {});
    EXPECT(saved.contains("[SPEAKER_00] Hello"));

    // --out pointing to an unwritable path (a directory) returns kExitFailed with an error message
    const RunResult bad_out = exec_cmd({"transcribe", wav_file.string(), "--out", tmp.path().string()}, env);
    EXPECT(bad_out.code == kExitFailed && bad_out.err.contains("could not write"));

    // Empty file fails before upload
    const fs::path empty_file = tmp.path() / "empty.wav";
    {
        std::ofstream ef(empty_file, std::ios::binary);
    }
    const RunResult empty_res = exec_cmd({"transcribe", empty_file.string()}, env);
    EXPECT(empty_res.code == kExitFailed);

    // Server error -> kExitFailed with server error message
    cap.return_error = true;
    const RunResult srv_err = exec_cmd({"transcribe", wav_file.string()}, env);
    EXPECT(srv_err.code == kExitFailed);
    EXPECT(srv_err.err.contains("audio runtime not installed"));

    svr.stop();
    th.join();

    // Server down -> kExitServerDown
    const RunResult down = exec_cmd({"transcribe", wav_file.string()}, env);
    EXPECT(down.code == kExitServerDown);
    EXPECT(down.err.contains("tona start"));
}

void test_transcribe_rejects_deep_and_oversized_error_json() {
    const tona::test::TempDir tmp("cli-transcribe-errjson");
    const fs::path wav_file = tmp.path() / "clip.wav";
    {
        std::ofstream f(wav_file, std::ios::binary);
        static constexpr char kHeader[] = {'R', 'I', 'F', 'F', 0x24, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' '};
        f.write(kHeader, sizeof(kHeader));
    }
    httplib::Server svr;
    Capture cap;
    cap.return_error = true;
    svr.Post("/v1/audio/transcriptions",
             [&](const httplib::Request& req, httplib::Response& res) { cap.handle(req, res); });
    const int port = svr.bind_to_any_port("127.0.0.1");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    Env env = Env::for_checkout(tmp.path().string());
    env.port = port;

    cap.error_body = std::string(2000, '[') + std::string(2000, ']');
    const RunResult deep_err = exec_cmd({"transcribe", wav_file.string()}, env);
    EXPECT(deep_err.code == kExitFailed && deep_err.err.contains("HTTP 503"));

    cap.error_body = std::string(R"({"error":{"message":")") + std::string(size_t(2) << 20, 'a') + R"("}})";
    const RunResult huge_err = exec_cmd({"transcribe", wav_file.string()}, env);
    EXPECT(huge_err.code == kExitFailed && huge_err.err.contains("HTTP 503"));

    svr.stop();
    th.join();
}

// The server's message is untrusted: an OSC 52 clipboard write or a screen clear in it must not reach the terminal
void test_transcribe_error_text_is_sanitized() {
    const tona::test::TempDir tmp("cli-transcribe-esc");
    const fs::path wav_file = tmp.path() / "clip.wav";
    {
        std::ofstream f(wav_file, std::ios::binary);
        static constexpr char kHeader[] = {'R', 'I', 'F', 'F', 0x24, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' '};
        f.write(kHeader, sizeof(kHeader));
    }
    httplib::Server svr;
    Capture cap;
    cap.return_error = true;
    cap.error_body = nlohmann::json({{"error", {{"message", "\x1b]52;c;ZXZpbA==\x07\x1b[2Jbad request"}}}}).dump();
    svr.Post("/v1/audio/transcriptions",
             [&](const httplib::Request& req, httplib::Response& res) { cap.handle(req, res); });
    const int port = svr.bind_to_any_port("127.0.0.1");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();
    Env env = Env::for_checkout(tmp.path().string());
    env.port = port;
    const RunResult r = exec_cmd({"transcribe", wav_file.string()}, env);
    EXPECT(r.code == kExitFailed && r.err.contains("bad request"));
    EXPECT(!r.err.contains('\x1b') && !r.err.contains('\x07'));
    svr.stop();
    th.join();
}

void test_transcribe_api_key_isolation_and_none() {
    const tona::test::TempDir tmp("cli-transcribe-auth");
    const fs::path wav_file = tmp.path() / "clip.wav";
    {
        std::ofstream f(wav_file, std::ios::binary);
        static constexpr char kHeader[] = {'R', 'I', 'F', 'F', 0x24, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' '};
        f.write(kHeader, sizeof(kHeader));
    }
    const fs::path local_key = tmp.path() / "local.key";
    const fs::path remote_key = tmp.path() / "remote.key";
    std::ofstream(local_key) << "local-stt-key\n";
    std::ofstream(remote_key) << "remote-stt-key\n";
    fs::create_directories(tmp.path() / "work");

    httplib::Server svr;
    Capture cap;
    svr.Post("/v1/audio/transcriptions",
             [&](const httplib::Request& req, httplib::Response& res) { cap.handle(req, res); });
    const int port = svr.bind_to_any_port("127.0.0.1");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    Env env = Env::for_checkout(tmp.path().string());
    env.port = port;
    std::ofstream(env.conf) << "TONA_API_KEY_FILE=" << local_key.string() << "\n";
    tona::test::unset_env("TONA_API_KEY_FILE");

    EXPECT(exec_cmd({"transcribe", wav_file.string()}, env).code == kExitOk);
    EXPECT(cap.auth == "Bearer local-stt-key");

    // TONA_API_KEY_FILE=none never reads ./none from CWD
    const fs::path prev_cwd = fs::current_path();
    std::ofstream(tmp.path() / "none") << "trap-key\n";
    fs::current_path(tmp.path());
    tona::test::set_env("TONA_API_KEY_FILE", "none");
    cap.auth.clear();
    const RunResult none_res = exec_cmd({"transcribe", wav_file.string()}, env);
    fs::current_path(prev_cwd);
    tona::test::unset_env("TONA_API_KEY_FILE");
    EXPECT(none_res.code == kExitOk && cap.auth.empty());

    // Explicit env TONA_API_KEY_FILE overrides TONA_API_KEY_FILE=none in tona.conf
    std::ofstream(env.conf) << "TONA_API_KEY_FILE=none\n";
    tona::test::set_env("TONA_API_KEY_FILE", remote_key.string().c_str());
    cap.auth.clear();
    EXPECT(exec_cmd({"transcribe", wav_file.string()}, env).code == kExitOk);
    EXPECT(cap.auth == "Bearer remote-stt-key");
    tona::test::unset_env("TONA_API_KEY_FILE");

    svr.stop();
    th.join();

#ifdef __linux__
    // Non-loopback host (--url http://127.0.0.2:<port>) must NOT receive local key when TONA_API_KEY_FILE is unset
    httplib::Server remote_svr;
    Capture rcap;
    remote_svr.Post("/v1/audio/transcriptions",
                    [&](const httplib::Request& req, httplib::Response& res) { rcap.handle(req, res); });
    if (const int rport = remote_svr.bind_to_any_port("127.0.0.2"); rport > 0) {
        std::thread rth([&] { remote_svr.listen_after_bind(); });
        remote_svr.wait_until_ready();
        std::ofstream(env.conf) << "TONA_API_KEY_FILE=" << local_key.string() << "\n";
        const std::string rurl = "http://127.0.0.2:" + std::to_string(rport);
        EXPECT(exec_cmd({"transcribe", wav_file.string(), "--url", rurl}, env).code == kExitOk);
        EXPECT(rcap.auth.empty());
        remote_svr.stop();
        rth.join();
    }
#endif
}

}  // namespace

int main() {
    return tona::test::run("test_client_transcribe", [] {
        test_usage_and_input_errors();
        test_unknown_option_before_missing_value();
        test_model_and_language_are_checked();
        test_upload_and_server_responses();
        test_transcribe_rejects_deep_and_oversized_error_json();
        test_transcribe_error_text_is_sanitized();
        test_transcribe_api_key_isolation_and_none();
    });
}
