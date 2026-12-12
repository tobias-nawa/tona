// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/transcribe_cmd.h"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <ostream>
#include <string>
#include <vector>

#include "base/env.h"
#include "base/io/httplib_include.h"
#include "core/config.h"
#include "core/sys.h"
#include "third_party/nlohmann/json.hpp"

namespace tona::client {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

constexpr uint64_t kMaxTranscribeFileBytes = 256ULL << 20;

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

constexpr const char* kTranscribeUsage =
    "usage: tona transcribe <file|-> [--model ID] [--language CODE] "
    "[--format text|json|verbose_json|srt|vtt] [--diarize] [--max-speakers N] [--out FILE] [--url URL]\n";

bool valid_format(const std::string& f) {
    return f == "text" || f == "json" || f == "verbose_json" || f == "srt" || f == "vtt";
}

bool parse_value_opt(const std::vector<std::string>& args, size_t& i, TranscribeOptions& o, std::string& err) {
    const std::string& flag = args[i];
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
        int n = 0;
        const auto r = std::from_chars(val.data(), val.data() + val.size(), n);
        if (r.ec != std::errc() || r.ptr != val.data() + val.size() || n < 1 || n > 8) {
            err = "--max-speakers must be an integer between 1 and 8";
            return false;
        }
        o.max_speakers = n;
    } else {
        err = "unknown option " + flag;
        return false;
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
        bytes.assign(std::istreambuf_iterator<char>(std::cin), {});
        if (bytes.size() > kMaxTranscribeFileBytes) {
            err = "standard input exceeds 256 MB limit";
            return false;
        }
        if (bytes.empty()) {
            err = "standard input is empty";
            return false;
        }
        return true;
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

std::string load_api_key(const Env& env) {
    const install::Settings s = load_settings(env);
    if (!s.api_key) return {};
    std::string path;
    if (const char* v = tona::env::text("TONA_API_KEY_FILE"); v && *v) {
        path = v;
    } else {
        const install::Values conf = install::read_values(env.conf);
        const auto it = conf.find("TONA_API_KEY_FILE");
        if (it != conf.end() && !it->second.empty() && it->second != "none")
            path = it->second;
        else
            path = install::native_path(install::config_dir() + "/api-key");
    }
    std::string key = install::read_file(path);
    while (!key.empty() && (key.back() == '\n' || key.back() == '\r')) key.pop_back();
    return key;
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
    const json j = json::parse(body, nullptr, false);
    if (j.is_object() && j.contains("error") && j["error"].is_object() && j["error"].contains("message") &&
        j["error"]["message"].is_string()) {
        return j["error"]["message"].get<std::string>();
    }
    return "HTTP " + std::to_string(status);
}

}  // namespace

int run_transcribe(const std::vector<std::string>& args, const Env& env, Io& io) {
    TranscribeOptions o;
    std::string err;
    if (!parse_args(args, o, err)) {
        if (err == "help") {
            *io.out << kTranscribeUsage;
            return kExitOk;
        }
        *io.err << "tona transcribe: " << err << "\n" << kTranscribeUsage;
        return kExitUsage;
    }
    std::string audio_bytes, filename;
    if (!read_audio_input(o.file, audio_bytes, filename, err)) {
        *io.err << "tona transcribe: " << err << "\n";
        return kExitFailed;
    }
    const std::string base_url = o.url.empty() ? env.url() : o.url;
    httplib::Client cli(base_url);
    cli.set_connection_timeout(5, 0);
    cli.set_read_timeout(600, 0);
    httplib::Headers headers;
    if (const std::string key = load_api_key(env); !key.empty()) headers.emplace("Authorization", "Bearer " + key);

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
