// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// OpenAI API: POST /v1/audio/transcriptions (multipart/form-data, optional speaker diarization).
#include "server/audio/routes_audio.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include "base/io/httplib_include.h"
#include "media/audio/format.h"
#include "media/audio/service.h"

namespace tona::server {

namespace {

struct ParsedAudioForm {
    tona::audio::TranscribeRequest req;
    tona::audio::ResponseFormat format = tona::audio::ResponseFormat::Json;
    std::string filename;
    std::string_view file_bytes;
};

void audio_error(httplib::Response& res, int status, const std::string& type, const std::string& code,
                 const std::string& message) {
    send_error(res, status, {{"error", {{"message", message}, {"type", type}, {"code", code}}}});
}

std::string lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool parse_bool_field(const std::string& raw, bool& out) {
    const std::string v = lower_ascii(raw);
    if (v == "true" || v == "1" || v == "yes") {
        out = true;
        return true;
    }
    if (v == "false" || v == "0" || v == "no") {
        out = false;
        return true;
    }
    return false;
}

bool parse_int_field(const std::string& raw, int& out) {
    const auto r = std::from_chars(raw.data(), raw.data() + raw.size(), out);
    return r.ec == std::errc() && r.ptr == raw.data() + raw.size();
}

bool parse_float_field(const std::string& raw, float& out) {
    char* end = nullptr;
    const float v = std::strtof(raw.c_str(), &end);
    if (!end || end != raw.c_str() + raw.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool parse_granularities(const httplib::MultipartFormData& form, tona::audio::TranscribeRequest& req,
                         std::string& err) {
    std::vector<std::string> vals = form.get_fields("timestamp_granularities[]");
    const std::vector<std::string> alt = form.get_fields("timestamp_granularities");
    vals.insert(vals.end(), alt.begin(), alt.end());
    if (vals.empty()) return true;
    req.word_timestamps = false;
    req.segment_timestamps = false;
    for (const std::string& raw : vals) {
        const std::string v = lower_ascii(raw);
        if (v == "word") {
            req.word_timestamps = true;
        } else if (v == "segment") {
            req.segment_timestamps = true;
        } else {
            err = "timestamp_granularities[] must be 'word' or 'segment'";
            return false;
        }
    }
    return true;
}

bool parse_diarize_fields(const httplib::MultipartFormData& form, tona::audio::TranscribeRequest& req,
                          std::string& err) {
    if (form.has_field("diarize") && !parse_bool_field(form.get_field("diarize"), req.diarize)) {
        err = "diarize must be true or false";
        return false;
    }
    if (form.has_field("max_speakers")) {
        int n = 0;
        if (!parse_int_field(form.get_field("max_speakers"), n) || n < 1 || n > 8) {
            err = "max_speakers must be an integer between 1 and 8";
            return false;
        }
        req.max_speakers = n;
    }
    return true;
}

bool parse_optional_fields(const httplib::MultipartFormData& form, ParsedAudioForm& out, std::string& err) {
    if (form.has_field("model")) {
        out.req.model = form.get_field("model");
        if (!out.req.model.empty() && !tona::audio::is_valid_audio_model_id(out.req.model)) {
            err = "model must be a valid model identifier (letters, digits, '.', '_', '-')";
            return false;
        }
    }
    if (form.has_field("language")) out.req.language = form.get_field("language");
    if (form.has_field("prompt")) out.req.prompt = form.get_field("prompt");
    if (form.has_field("response_format")) {
        const auto parsed = tona::audio::parse_response_format(form.get_field("response_format"));
        if (!parsed) {
            err = "response_format must be one of json, text, verbose_json, srt, vtt";
            return false;
        }
        out.format = *parsed;
    }
    if (form.has_field("temperature")) {
        float temp = 0.0f;
        if (!parse_float_field(form.get_field("temperature"), temp) || temp < 0.0f || temp > 1.0f) {
            err = "temperature must be a number between 0 and 1";
            return false;
        }
        out.req.temperature = temp;
    }
    return parse_diarize_fields(form, out.req, err) && parse_granularities(form, out.req, err);
}

void send_service_error(httplib::Response& res, const tona::audio::AudioError& err) {
    using tona::audio::AudioErrorKind;
    if (err.kind == AudioErrorKind::PayloadTooLarge) {
        return audio_error(res, 413, "invalid_request_error", err.code, err.message);
    }
    if (err.kind == AudioErrorKind::InvalidInput || err.kind == AudioErrorKind::UnsupportedFormat) {
        return audio_error(res, 400, "invalid_request_error", err.code, err.message);
    }
    if (err.kind == AudioErrorKind::RuntimeMissing || err.kind == AudioErrorKind::ModelMissing) {
        return audio_error(res, 503, "server_error", err.code, err.message);
    }
    audio_error(res, 500, "server_error", err.code.empty() ? "audio_error" : err.code, err.message);
}

void handle_transcriptions(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    const auto file_it = req.form.files.find("file");
    if (file_it == req.form.files.end()) {
        return audio_error(res, 400, "invalid_request_error", "missing_file",
                           "multipart/form-data request must include a 'file' field");
    }
    const httplib::FormData& file = file_it->second;
    if (file.content.empty()) {
        return audio_error(res, 400, "invalid_request_error", "empty_file", "uploaded audio file is empty");
    }
    if (file.content.size() > ctx.opt.max_audio_bytes) {
        return audio_error(res, 413, "invalid_request_error", "payload_too_large",
                           "uploaded audio file exceeds the maximum allowed size");
    }
    ParsedAudioForm parsed;
    parsed.filename = file.filename;
    parsed.file_bytes = std::string_view(file.content);
    std::string err;
    if (!parse_optional_fields(req.form, parsed, err)) {
        return audio_error(res, 400, "invalid_request_error", "invalid_parameter", err);
    }
    const std::shared_ptr<tona::audio::AudioService> svc = ctx.audio;
    if (!svc) {
        return audio_error(res, 503, "server_error", "audio_runtime_missing", "Audio service is not initialized");
    }
    const auto result = svc->transcribe_bytes(parsed.file_bytes, parsed.filename, parsed.req);
    if (!result.ok()) return send_service_error(res, result.error);

    const bool include_words = parsed.req.word_timestamps || parsed.req.diarize;
    const auto formatted =
        tona::audio::format_transcription(result.value, parsed.format, include_words, parsed.req.segment_timestamps);
    // Every format carries the notes; the plain text, SRT, and VTT bodies have no place for them.
    for (const std::string& note : result.value.notes) res.set_header("X-Tona-Note", note);
    res.set_content(formatted.body, formatted.content_type);
}

}  // namespace

void register_audio_routes(ServerContext& ctx) {
    // Initialize AudioService once on the main thread before svr.listen() starts worker threads.
    if (!ctx.audio) {
        tona::audio::ServiceConfig cfg;
        cfg.models_dir = ctx.opt.models_dir;
        ctx.audio = std::make_shared<tona::audio::AudioService>(std::move(cfg));
    }
    // Allow up to max_audio_bytes plus multipart header overhead (default 256 MB + 4 MB) on the transport layer;
    // non-audio JSON routes enforce ctx.opt.max_json_body_bytes individually in register_gate and register_json_post.
    constexpr size_t kMultipartOverhead = 4ULL << 20;
    ctx.svr.set_payload_max_length(std::max(ctx.opt.max_json_body_bytes, ctx.opt.max_audio_bytes + kMultipartOverhead));
    ctx.svr.Post("/v1/audio/transcriptions",
                 [&ctx](const httplib::Request& req, httplib::Response& res) { handle_transcriptions(ctx, req, res); });
}

}  // namespace tona::server
