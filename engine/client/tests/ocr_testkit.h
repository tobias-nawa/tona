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

inline std::string ocr_json_reply(const std::string& model, const std::string& content) {
    return nlohmann::json(
               {{"model", model},
                {"choices",
                 nlohmann::json::array({{{"index", 0}, {"message", {{"role", "assistant"}, {"content", content}}}}})}})
        .dump();
}

struct OcrCapture {
    std::string model, prompt, image_url, auth, raw_response, default_doclang;
    int status = 200;
    std::string error_msg;

    void handle(const httplib::Request& req, httplib::Response& res) {
        auth = req.get_header_value("Authorization");
        if (status != 200) {
            res.status = status;
            res.set_content(nlohmann::json({{"error", {{"message", error_msg}}}}).dump(), "application/json");
            return;
        }
        if (!raw_response.empty()) {
            res.set_content(raw_response, "application/json");
            return;
        }
        const auto j = nlohmann::json::parse(req.body, nullptr, false);
        model = j.contains("model") && j["model"].is_string() ? j["model"].get<std::string>() : "";
        if (j.contains("messages") && j["messages"].is_array() && !j["messages"].empty()) {
            const auto& content = j["messages"][0]["content"];
            if (content.is_array()) {
                for (const auto& part : content) {
                    if (part["type"] == "text") prompt = part["text"].get<std::string>();
                    if (part["type"] == "image_url") image_url = part["image_url"]["url"].get<std::string>();
                }
            }
        }
        res.set_content(ocr_json_reply(model.empty() ? "granite-docling-v2" : model, default_doclang),
                        "application/json");
    }
};

struct ScopedOcrServer {
    httplib::Server svr;
    std::thread th;
    int port = -1;
    template <typename Fn>
    ScopedOcrServer(const char* host, Fn&& fn) {
        svr.Post("/v1/chat/completions", std::forward<Fn>(fn));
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
