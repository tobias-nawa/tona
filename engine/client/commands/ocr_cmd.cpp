// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/ocr_cmd.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <ostream>
#include <string>
#include <vector>

#include "base/env.h"
#include "base/io/httplib_include.h"
#include "client/commands/ocr_doclang.h"
#include "core/config.h"
#include "core/sys.h"
#include "third_party/nlohmann/json.hpp"

namespace tona::client {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

constexpr uint64_t kMaxOcrFileBytes = 64ULL << 20;
// Exact Granite Docling V2 page-to-DocLang instruction (app/internal/documents/ocr.go).
constexpr const char* kGraniteDoclingPrompt = "Convert this page to docling.";

constexpr const char* kOcrUsage =
    "usage: tona ocr <file> [--format markdown|text|json|doclang] [--out FILE] [--model ID] [--url URL]\n";

struct OcrOptions {
    std::string file;
    std::string format = "markdown";
    std::string out_path;
    std::string model;
    std::string url;
};

struct PageResult {
    int page = 1;
    std::string doclang;
    std::string markdown;
    std::string text;
};

struct TempDirGuard {
    fs::path dir;
    ~TempDirGuard() {
        if (dir.empty()) return;
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

bool valid_format(const std::string& f) { return f == "markdown" || f == "text" || f == "json" || f == "doclang"; }

bool parse_value_opt(const std::vector<std::string>& args, size_t& i, OcrOptions& o, std::string& err) {
    const std::string& flag = args[i];
    if (i + 1 >= args.size()) return err = "missing value for " + flag, false;
    const std::string& val = args[++i];
    if (flag == "--format") {
        if (!valid_format(val)) {
            err = "unknown format '" + val + "' (expected: markdown, text, json, doclang)";
            return false;
        }
        o.format = val;
    } else if (flag == "--out" || flag == "-o") {
        o.out_path = val;
    } else if (flag == "--model") {
        o.model = val;
    } else if (flag == "--url") {
        o.url = val;
    } else {
        err = "unknown option " + flag;
        return false;
    }
    return true;
}

bool parse_args(const std::vector<std::string>& args, OcrOptions& o, std::string& err) {
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--help" || a == "-h") {
            err = "help";
            return false;
        }
        if (a.starts_with('-')) {
            if (!parse_value_opt(args, i, o, err)) return false;
        } else if (o.file.empty()) {
            o.file = a;
        } else {
            err = "unexpected extra argument '" + a + "'";
            return false;
        }
    }
    if (o.file.empty()) err = "no image or PDF file given";
    return err.empty();
}

bool read_file_bounded(const fs::path& path, std::string& bytes, std::string& err) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) {
        err = path.string() + ": file not found or not readable";
        return false;
    }
    const uint64_t sz = fs::file_size(path, ec);
    if (ec || sz == 0 || sz > kMaxOcrFileBytes) {
        err = path.string() + ": file is empty or exceeds 64 MB limit";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = path.string() + ": could not open file";
        return false;
    }
    bytes.assign(std::istreambuf_iterator<char>(f), {});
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

std::string format_http_error(const std::string& body, int status) {
    std::string msg = "HTTP " + std::to_string(status);
    const json j = json::parse(body, nullptr, false);
    if (j.is_object() && j.contains("error") && j["error"].is_object() && j["error"].contains("message") &&
        j["error"]["message"].is_string()) {
        msg = j["error"]["message"].get<std::string>();
    }
    if (status == 400 || status == 501 || status == 503)
        msg += " (ensure a vision/OCR model such as granite-docling is loaded)";
    return msg;
}

struct OcrClientCtx {
    httplib::Client& cli;
    const httplib::Headers& headers;
    std::string base_url;
    std::string model;
};

struct PageInput {
    std::string mime;
    std::string bytes;
};

int post_ocr_page(const OcrClientCtx& ctx, const PageInput& page, std::string& raw_out, std::string& used_model,
                  std::string& err) {
    const std::string data_uri = "data:" + page.mime + ";base64," + base64_encode(page.bytes);
    json body = {
        {"messages", json::array({{{"role", "user"},
                                   {"content", json::array({{{"type", "image_url"}, {"image_url", {{"url", data_uri}}}},
                                                            {{"type", "text"}, {"text", kGraniteDoclingPrompt}}})}}})},
        {"temperature", 0.0},
        {"stream", false}};
    if (!ctx.model.empty()) body["model"] = ctx.model;
    const auto res = ctx.cli.Post("/v1/chat/completions", ctx.headers, body.dump(), "application/json");
    if (!res) {
        err =
            "server not reachable at " + ctx.base_url + " (" + httplib::to_string(res.error()) + "); run `tona start`";
        return kExitServerDown;
    }
    if (res->status != 200) {
        err = format_http_error(res->body, res->status);
        return kExitFailed;
    }
    const json resp = json::parse(res->body, nullptr, false);
    if (!resp.is_object() || !resp.contains("choices") || !resp["choices"].is_array() || resp["choices"].empty()) {
        err = "unexpected server response (missing choices)";
        return kExitFailed;
    }
    const auto& msg = resp["choices"][0]["message"];
    if (!msg.is_object() || !msg.contains("content") || !msg["content"].is_string()) {
        err = "unexpected server response (missing message content)";
        return kExitFailed;
    }
    raw_out = msg["content"].get<std::string>();
    if (resp.contains("model") && resp["model"].is_string()) used_model = resp["model"].get<std::string>();
    return kExitOk;
}

int extract_page_number(const fs::path& p) {
    const std::string stem = p.stem().string();
    const size_t dash = stem.rfind('-');
    if (dash == std::string::npos || dash + 1 >= stem.size()) return 0;
    try {
        return std::stoi(stem.substr(dash + 1));
    } catch (...) {
        return 0;
    }
}

bool render_pdf_pages(const fs::path& pdf_path, TempDirGuard& guard, std::vector<fs::path>& pages, std::string& err) {
    if (!install::which("pdftoppm")) {
        err = "PDF OCR requires pdftoppm (install poppler-utils / poppler) or use `tona app` for PDF OCR";
        return false;
    }
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    guard.dir = fs::temp_directory_path() / ("tona-ocr-" + std::to_string(stamp));
    std::error_code ec;
    fs::create_directories(guard.dir, ec);
    if (ec) {
        err = "could not create temporary directory for PDF rendering";
        return false;
    }
    const fs::path prefix = guard.dir / "page";
    const std::string cmd =
        "pdftoppm -png -r 150 " + install::shell_arg(pdf_path.string()) + " " + install::shell_arg(prefix.string());
    const install::RunResult rr = install::run(cmd);
    if (rr.status != 0) {
        err = "pdftoppm failed to render PDF: " + install::trim(rr.out);
        return false;
    }
    for (const auto& entry : fs::directory_iterator(guard.dir, ec))
        if (entry.is_regular_file() && entry.path().extension() == ".png") pages.push_back(entry.path());
    std::sort(pages.begin(), pages.end(), [](const fs::path& a, const fs::path& b) {
        const int pa = extract_page_number(a), pb = extract_page_number(b);
        return pa != pb ? pa < pb : a.filename().string() < b.filename().string();
    });
    if (pages.empty()) {
        err = "pdftoppm produced no pages for " + pdf_path.string();
        return false;
    }
    return true;
}

std::string format_output(const OcrOptions& o, const std::string& model, const std::vector<PageResult>& pages) {
    if (o.format == "json") {
        json arr = json::array();
        for (const PageResult& p : pages)
            arr.push_back({{"page", p.page}, {"markdown", p.markdown}, {"text", p.text}, {"doclang", p.doclang}});
        json doc = {{"file", o.file}, {"model", model}, {"format", o.format}, {"pages", arr}};
        return doc.dump(2) + "\n";
    }
    std::string out;
    for (size_t i = 0; i < pages.size(); ++i) {
        if (i > 0) out += (o.format == "markdown" ? "\n\n---\n\n" : o.format == "text" ? "\n\n" : "\n");
        if (o.format == "doclang")
            out += pages[i].doclang;
        else if (o.format == "text")
            out += pages[i].text;
        else
            out += pages[i].markdown;
    }
    if (!out.empty() && out.back() != '\n') out.push_back('\n');
    return out;
}

bool load_page_inputs(const OcrOptions& o, const std::string& mime, TempDirGuard& pdf_tmp,
                      std::vector<PageInput>& pages, std::string& err) {
    std::string raw_file;
    if (!read_file_bounded(o.file, raw_file, err)) return false;
    if (mime != "application/pdf") {
        pages.push_back({mime, std::move(raw_file)});
        return true;
    }
    std::vector<fs::path> pngs;
    if (!render_pdf_pages(o.file, pdf_tmp, pngs, err)) return false;
    for (const fs::path& png : pngs) {
        std::string img;
        if (!read_file_bounded(png, img, err)) return false;
        pages.push_back({"image/png", std::move(img)});
    }
    return true;
}

bool write_ocr_output(const std::string& out_path, const std::string& output, Io& io, std::string& err) {
    if (out_path.empty()) {
        *io.out << output;
        return true;
    }
    std::ofstream out(out_path, std::ios::binary);
    if (!out) return err = "could not write " + out_path, false;
    out.write(output.data(), static_cast<std::streamsize>(output.size()));
    if (!out) return err = "write failed for " + out_path, false;
    return true;
}

}  // namespace

int run_ocr(const std::vector<std::string>& args, const Env& env, Io& io) {
    OcrOptions o;
    std::string err;
    if (!parse_args(args, o, err)) {
        if (err == "help") return *io.out << kOcrUsage, kExitOk;
        *io.err << "tona ocr: " << err << "\n" << kOcrUsage;
        return kExitUsage;
    }
    const std::string mime = ocr_mime_for_path(o.file);
    if (mime.empty()) {
        *io.err << "tona ocr: unsupported file type '" << o.file
                << "' (supported: png, jpg, jpeg, webp, bmp, tif, tiff, pdf)\n";
        return kExitUsage;
    }
    TempDirGuard pdf_tmp;
    std::vector<PageInput> page_inputs;
    if (!load_page_inputs(o, mime, pdf_tmp, page_inputs, err))
        return *io.err << "tona ocr: " << err << "\n", kExitFailed;

    const std::string base_url = o.url.empty() ? env.url() : o.url;
    httplib::Client cli(base_url);
    cli.set_connection_timeout(5, 0);
    cli.set_read_timeout(600, 0);
    httplib::Headers headers;
    if (const std::string key = load_api_key(env); !key.empty()) headers.emplace("Authorization", "Bearer " + key);
    const OcrClientCtx ctx{cli, headers, base_url, o.model};

    std::vector<PageResult> results;
    std::string used_model = o.model;
    for (size_t i = 0; i < page_inputs.size(); ++i) {
        std::string raw_out;
        const int rc = post_ocr_page(ctx, page_inputs[i], raw_out, used_model, err);
        if (rc != kExitOk) return *io.err << "tona ocr: " << err << "\n", rc;
        const OcrPageText conv = convert_doclang(raw_out);
        results.push_back({static_cast<int>(i) + 1, std::move(raw_out), conv.markdown, conv.text});
    }
    if (!write_ocr_output(o.out_path, format_output(o, used_model, results), io, err))
        return *io.err << "tona ocr: " << err << "\n", kExitFailed;
    return kExitOk;
}

}  // namespace tona::client
