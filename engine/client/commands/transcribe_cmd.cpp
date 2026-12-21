// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/transcribe_cmd.h"

#include "client/commands/help.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <ostream>
#include <string>
#include <vector>

#include "base/io/httplib_include.h"
#include "base/json_safe.h"
#include "client/views/term.h"
#include "core/catalog.h"
#include "core/flow.h"
#include "offer/offer.h"

namespace tona::client {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

constexpr uint64_t kMaxTranscribeFileBytes = 256ULL << 20;
constexpr size_t kMaxResponseBytes = size_t(64) << 20;  // verbose_json with word timestamps is large, not unbounded
constexpr size_t kMaxErrorBodyBytes = size_t(2) << 20;  // 2 MiB cap on HTTP error JSON bodies

struct TranscribeOptions {
    std::string file;
    std::string model;
    std::string language;
    std::string format = "text";
    std::string out_path;
    std::string url;
    bool diarize = false;
    int max_speakers = 0;
};

bool valid_format(const std::string& f) {
    return f == "text" || f == "json" || f == "verbose_json" || f == "srt" || f == "vtt";
}

bool known_value_option(const std::string& flag) {
    for (const char* known : {"--model", "--language", "--lang", "--format", "--out", "-o", "--url", "--max-speakers"})
        if (flag == known) return true;
    return false;
}

bool parse_max_speakers(const std::string& val, TranscribeOptions& o, std::string& err) {
    int n = 0;
    const auto r = std::from_chars(val.data(), val.data() + val.size(), n);
    if (r.ec != std::errc() || r.ptr != val.data() + val.size() || n < 1 || n > 8) {
        err = "--max-speakers must be an integer between 1 and 8";
        return false;
    }
    o.max_speakers = n;
    return true;
}

bool parse_value_opt(const std::vector<std::string>& args, size_t& i, TranscribeOptions& o, std::string& err) {
    const std::string& flag = args[i];
    // An option that does not exist is the first thing to say, even when its value is missing too
    if (!known_value_option(flag)) {
        err = "unknown option " + flag;
        return false;
    }
    if (i + 1 >= args.size()) {
        err = "missing value for " + flag;
        return false;
    }
    const std::string& val = args[++i];
    if (flag == "--model") {
        o.model = val;
    } else if (flag == "--language" || flag == "--lang") {
        o.language = val;
    } else if (flag == "--format") {
        if (!valid_format(val)) {
            err = "unknown format '" + val + "' (expected: text, json, verbose_json, srt, vtt)";
            return false;
        }
        o.format = val;
    } else if (flag == "--out" || flag == "-o") {
        o.out_path = val;
    } else if (flag == "--url") {
        o.url = val;
    } else if (flag == "--max-speakers") {
        return parse_max_speakers(val, o, err);
    }
    return true;
}

bool parse_args(const std::vector<std::string>& args, TranscribeOptions& o, std::string& err) {
    for (size_t i = 0; i < args.size(); i++) {
        const std::string& a = args[i];
        if (a == "--diarize") {
            o.diarize = true;
        } else if (a == "--help" || a == "-h") {
            err = "help";
            return false;
        } else if (a != "-" && a.starts_with('-')) {
            if (!parse_value_opt(args, i, o, err)) return false;
        } else if (o.file.empty()) {
            o.file = a;
        } else {
            err = "unexpected extra argument '" + a + "'";
            return false;
        }
    }
    if (o.file.empty()) err = "no audio file given (a path, or - for standard input)";
    return err.empty();
}

bool read_audio_input(const std::string& path, std::string& bytes, std::string& filename, std::string& err) {
    if (path == "-") {
        filename = "stdin.wav";
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY);
#endif
        return read_audio_stream(std::cin, kMaxTranscribeFileBytes, bytes, err);
    }
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) {
        err = path + ": file not found or not readable";
        return false;
    }
    const uint64_t sz = fs::file_size(path, ec);
    if (ec || sz == 0 || sz > kMaxTranscribeFileBytes) {
        err = path + ": file is empty or exceeds 256 MB limit";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = path + ": could not open file";
        return false;
    }
    bytes.assign(std::istreambuf_iterator<char>(f), {});
    filename = fs::path(path).filename().string();
    return true;
}

httplib::UploadFormDataItems build_form(const TranscribeOptions& o, std::string bytes, const std::string& filename) {
    httplib::UploadFormDataItems items;
    items.push_back({"file", std::move(bytes), filename, "application/octet-stream"});
    if (!o.model.empty()) items.push_back({"model", o.model, "", ""});
    if (!o.language.empty()) items.push_back({"language", o.language, "", ""});
    items.push_back({"response_format", o.format, "", ""});
    if (o.format == "verbose_json") {
        items.push_back({"timestamp_granularities[]", "segment", "", ""});
        items.push_back({"timestamp_granularities[]", "word", "", ""});
    }
    if (o.diarize) items.push_back({"diarize", "true", "", ""});
    if (o.max_speakers > 0) items.push_back({"max_speakers", std::to_string(o.max_speakers), "", ""});
    return items;
}

std::string extract_error_message(const std::string& body, int status) {
    if (body.size() > kMaxErrorBodyBytes) return "HTTP " + std::to_string(status);
    const json j = tona::safe_json_parse(body);
    if (j.is_object() && j.contains("error") && j["error"].is_object() && j["error"].contains("message") &&
        j["error"]["message"].is_string()) {
        // Untrusted server text: an escape sequence must not reach the terminal
        return top::sanitize_terminal_text(j["error"]["message"].get<std::string>());
    }
    return "HTTP " + std::to_string(status);
}

std::string joined(const std::vector<std::string>& v) {
    std::string out;
    for (const std::string& x : v) out += (out.empty() ? "" : ", ") + x;
    return out;
}

// The audio models of this installation that turn speech into text (not the speaker-label model)
std::vector<std::string> installed_transcription_models(const Env& env) {
    std::vector<std::string> out;
    for (const install::ModelInfo& m : install::catalog_of(env.target())) {
        const offer::ModelCard* c = offer::model_card(m.id);
        const bool asr = c && std::ranges::find(c->tasks, "transcription") != c->tasks.end();
        if (m.present && asr) out.push_back(m.id);
    }
    return out;
}

std::string language_base(std::string l) {
    std::ranges::transform(l, l.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return l.substr(0, l.find_first_of("-_"));
}

}  // namespace

AudioChoice check_audio_choice(const std::string& model, const std::string& language,
                               const std::vector<std::string>& installed_audio) {
    AudioChoice r;
    r.model = model;
    std::string id = model.empty() ? std::string() : install::resolve_model(model);
    if (!model.empty()) {
        const bool known = !id.empty() && std::ranges::find(installed_audio, id) != installed_audio.end();
        if (known) {
            r.model = id;
        } else if (!installed_audio.empty()) {
            r.error = "unknown audio model '" + model + "'; installed: " + joined(installed_audio);
            return r;
        }
    }
    const offer::ModelCard* card = id.empty() ? nullptr : offer::model_card(id);
    if (language.empty() || !card) return r;
    if (card->spoken.empty()) {
        r.notice = "no language list is recorded for " + card->name + "; --language " + language +
                   " is passed on and may be ignored";
    } else if (std::ranges::find(card->spoken, language_base(language)) == card->spoken.end()) {
        r.error =
            "--language " + language + " is not one of the languages of " + card->name + ": " + joined(card->spoken);
    }
    return r;
}

bool read_audio_stream(std::istream& in, size_t max_bytes, std::string& bytes, std::string& err) {
    bytes.clear();
    std::array<char, 65536> buf{};
    while (in) {
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = in.gcount();
        if (got <= 0) break;
        if (static_cast<size_t>(got) > max_bytes - bytes.size()) {
            bytes.clear();
            err = "standard input exceeds 256 MB limit";
            return false;
        }
        bytes.append(buf.data(), static_cast<size_t>(got));
    }
    if (bytes.empty()) {
        err = "standard input is empty";
        return false;
    }
    return true;
}

namespace {

// Another server (--url) has its own models: only this installation's models can be compared with
int apply_audio_choice(TranscribeOptions& o, const Env& env, Io& io) {
    if (!o.url.empty()) return kExitOk;
    const AudioChoice choice = check_audio_choice(o.model, o.language, installed_transcription_models(env));
    if (!choice.error.empty()) return usage_error(*io.err, "transcribe", choice.error);
    if (!choice.notice.empty()) *io.err << "tona transcribe: " << choice.notice << "\n";
    o.model = choice.model;
    return kExitOk;
}

}  // namespace

int run_transcribe(const std::vector<std::string>& args, const Env& env, Io& io) {
    TranscribeOptions o;
    std::string err;
    if (!parse_args(args, o, err)) {
        if (err == "help") return *io.out << command_usage("transcribe"), kExitOk;
        return usage_error(*io.err, "transcribe", err);
    }
    if (const int bad = apply_audio_choice(o, env, io); bad != kExitOk) return bad;
    std::string audio_bytes, filename;
    if (!read_audio_input(o.file, audio_bytes, filename, err)) {
        *io.err << "tona transcribe: " << err << "\n";
        return kExitFailed;
    }
    const std::string base_url = o.url.empty() ? env.url() : o.url;
    httplib::Client cli(base_url);
    cli.set_connection_timeout(5, 0);
    cli.set_read_timeout(600, 0);
    cli.set_payload_max_length(kMaxResponseBytes);
    httplib::Headers headers;
    if (const std::string key = load_api_key_for_url(env, base_url); !key.empty())
        headers.emplace("Authorization", "Bearer " + key);

    const auto items = build_form(o, std::move(audio_bytes), filename);
    const auto res = cli.Post("/v1/audio/transcriptions", headers, items);
    if (!res) {
        *io.err << "tona transcribe: server not reachable at " << base_url << " (" << httplib::to_string(res.error())
                << "); run `tona start`\n";
        return kExitServerDown;
    }
    if (res->status != 200) {
        *io.err << "tona transcribe: " << extract_error_message(res->body, res->status) << "\n";
        return kExitFailed;
    }
    // Parts of the recording that gave no text: said on stderr so the text on stdout stays clean.
    const auto notes = res->headers.equal_range("X-Tona-Note");
    for (auto it = notes.first; it != notes.second; ++it) {
        *io.err << "tona transcribe: note: " << top::sanitize_terminal_text(it->second) << "\n";
    }
    if (!o.out_path.empty()) {
        std::ofstream out(o.out_path, std::ios::binary);
        if (!out) {
            *io.err << "tona transcribe: could not write " << o.out_path << "\n";
            return kExitFailed;
        }
        out.write(res->body.data(), static_cast<std::streamsize>(res->body.size()));
        out.flush();
        if (!out) {
            *io.err << "tona transcribe: could not write " << o.out_path << "\n";
            return kExitFailed;
        }
        return kExitOk;
    }
    *io.out << res->body;
    if (!res->body.empty() && res->body.back() != '\n') *io.out << "\n";
    return kExitOk;
}

}  // namespace tona::client
