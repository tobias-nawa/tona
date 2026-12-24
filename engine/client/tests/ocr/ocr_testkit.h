// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared helpers for `tona ocr` CLI tests (command runner, local mock HTTP server, tiny fixture writers).
#pragma once

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "base/io/httplib_include.h"
#include "client/commands/commands.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

namespace tona::test {

struct OcrRunResult {
    int code = 0;
    std::string out, err;
};

inline OcrRunResult exec_ocr_cmd(const std::vector<std::string>& args, const client::Env& env) {
    client::Services svc;
    std::ostringstream out, err;
    client::Io io;
    io.out = &out;
    io.err = &err;
    const int code = client::run_command(args, env, svc, io);
    return {code, out.str(), err.str()};
}

inline void write_text_file(const std::filesystem::path& path, const std::string& body) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream f(path, std::ios::binary);
    f << body;
}

inline void write_tiny_png(const std::filesystem::path& path) {
    std::ofstream f(path, std::ios::binary);
    static constexpr unsigned char kPng[] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    f.write(reinterpret_cast<const char*>(kPng), sizeof(kPng));
}

// A page as POST /v1/ocr answers it (data/contracts/schemas/ocr.schema.json)
inline nlohmann::json ocr_block(const std::string& type, const std::string& content, bool merge_prev = false) {
    return {
        {"type", type}, {"bbox", {0.1, 0.1, 0.9, 0.2}}, {"angle", 0}, {"content", content}, {"merge_prev", merge_prev}};
}

inline std::string ocr_json_reply(const std::string& markdown, const nlohmann::json& blocks, int page = 1) {
    return nlohmann::json({{"model", "mineru-2.5-pro"},
                           {"page", page},
                           {"width", 1191},
                           {"height", 1685},
                           {"markdown", markdown},
                           {"blocks", blocks}})
        .dump();
}

// The error answer of the route (OpenAI shape)
inline std::string ocr_error_reply(const std::string& message, const std::string& type) {
    return nlohmann::json({{"error", {{"message", message}, {"type", type}}}}).dump();
}

struct OcrCapture {
    std::string image, language, auth, raw_response, reply;
    int page = 0, requests = 0;
    int status = 200;
    std::string error_msg;

    void handle(const httplib::Request& req, httplib::Response& res) {
        auth = req.get_header_value("Authorization");
        ++requests;
        if (status != 200) {
            res.status = status;
            res.set_content(ocr_error_reply(error_msg, status >= 500 ? "server_error" : "invalid_request_error"),
                            "application/json");
            return;
        }
        if (!raw_response.empty()) {
            res.set_content(raw_response, "application/json");
            return;
        }
        const auto j = nlohmann::json::parse(req.body, nullptr, false);
        image = j.contains("image") && j["image"].is_string() ? j["image"].get<std::string>() : "";
        language = j.contains("language") && j["language"].is_string() ? j["language"].get<std::string>() : "";
        page = j.contains("page") && j["page"].is_number_integer() ? j["page"].get<int>() : 0;
        res.set_content(reply, "application/json");
    }
};

struct ScopedOcrServer {
    httplib::Server svr;
    std::thread th;
    int port = -1;
    template <typename Fn>
    ScopedOcrServer(const char* host, Fn&& fn) {
        svr.Post("/v1/ocr", std::forward<Fn>(fn));
        port = svr.bind_to_any_port(host);
        if (port > 0) {
            th = std::thread([this] { svr.listen_after_bind(); });
            svr.wait_until_ready();
        }
    }
    void stop() {
        if (th.joinable()) svr.stop(), th.join();
    }
    ~ScopedOcrServer() { stop(); }
};

}  // namespace tona::test
