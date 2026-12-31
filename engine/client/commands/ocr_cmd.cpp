// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/ocr_cmd.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include "base/env.h"
#include "base/io/httplib_include.h"
#include "base/json_safe.h"
#include "client/commands/help.h"
#include "client/commands/ocr_blocks.h"
#include "client/commands/ocr_input.h"
#include "client/commands/ocr_markdown.h"
#include "client/commands/ocr_parse_proc.h"
#include "client/commands/ocr_table_join.h"
#include "client/reach_http.h"
#include "client/views/term.h"
#include "core/sys.h"
#include "third_party/nlohmann/json.hpp"

namespace tona::client {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

constexpr uint64_t kMaxOcrFileBytes = 64ULL << 20;
constexpr uint64_t kMaxPdfInputBytes = 50ULL << 20;  // matches tona-parse doc.MaxInput
constexpr size_t kMaxPageImageB64 = 3ULL << 20;      // matches parseclient::maxPageImageB64
constexpr size_t kMaxOcrResponseBytes = 16ULL << 20;
constexpr int kPdfRenderMaxDim = 1600;  // matches parseclient::DefaultRenderDim
constexpr int kMaxPdfPages = 2000;
struct OcrOptions {
    std::string file;
    std::string format = "markdown";
    std::string out_path;
    std::string language;
    std::string url;
};

// One page as POST /v1/ocr answers it (data/contracts/schemas/ocr.schema.json)
struct PageResult {
    int page = 1;
    int width = 0;
    int height = 0;
    std::string markdown;
    std::string text;  // the blocks as plain text
    json blocks = json::array();
};

bool valid_format(const std::string& f) { return f == "markdown" || f == "text" || f == "json"; }

bool parse_value_opt(const std::vector<std::string>& args, size_t& i, OcrOptions& o, std::string& err) {
    const std::string& flag = args[i];
    if (i + 1 >= args.size()) return err = "missing value for " + flag, false;
    const std::string& val = args[++i];
    if (flag == "--format") {
        if (val == "doclang") {
            err = "the doclang format is gone: --format json carries the blocks of every page";
            return false;
        }
        if (!valid_format(val)) {
            err = "unknown format '" + val + "' (expected: markdown, text, json)";
            return false;
        }
        o.format = val;
    } else if (flag == "--out" || flag == "-o") {
        o.out_path = val;
    } else if (flag == "--language") {
        o.language = val;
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

bool read_json_string(const json& obj, const char* key, std::string& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_string()) return false;
    out = it->get<std::string>();
    return true;
}

bool read_json_int(const json& obj, const char* key, int& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number_integer()) return false;
    if (it->is_number_unsigned()) {
        const uint64_t u = it->get<uint64_t>();
        if (u > static_cast<uint64_t>(std::numeric_limits<int>::max())) return false;
        out = static_cast<int>(u);
        return true;
    }
    const int64_t v = it->get<int64_t>();
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
    out = static_cast<int>(v);
    return true;
}

std::string format_http_error(const std::string& body, int status) {
    std::string msg = "HTTP " + std::to_string(status);
    const json j = tona::safe_json_parse(body);
    if (j.is_object() && j.contains("error") && j["error"].is_object()) {
        std::string server_msg;
        // A server's text is untrusted: an escape sequence in it would reach the terminal (clipboard, screen rewrite)
        if (read_json_string(j["error"], "message", server_msg)) msg = top::sanitize_terminal_text(server_msg);
    }
    return msg;
}

struct OcrClientCtx {
    httplib::Client& cli;
    const httplib::Headers& headers;
    std::string base_url;
    std::string language;
};

struct PageInput {
    std::string mime;
    std::string base64;
};

bool valid_block(const json& b) {
    if (!b.is_object()) return false;
    const auto bbox = b.find("bbox");
    if (bbox == b.end() || !bbox->is_array() || bbox->size() != 4 ||
        !std::ranges::all_of(*bbox, [](const json& v) { return v.is_number(); }))
        return false;
    for (const char* key : {"type", "content"})
        if (!b.contains(key) || !b[key].is_string()) return false;
    return true;
}

// The answer of POST /v1/ocr for one page: the model, the size of the page, its Markdown and its blocks
bool parse_ocr_response(const std::string& body, PageResult& page, std::string& used_model, std::string& err) {
    const json resp = tona::safe_json_parse(body);
    if (!resp.is_object() || !read_json_string(resp, "markdown", page.markdown) || !resp.contains("blocks") ||
        !resp["blocks"].is_array() || !std::ranges::all_of(resp["blocks"], valid_block)) {
        err = "unexpected server response (not the answer of /v1/ocr)";
        return false;
    }
    read_json_string(resp, "model", used_model);
    read_json_int(resp, "width", page.width);
    read_json_int(resp, "height", page.height);
    page.blocks = resp["blocks"];
    page.text = blocks_to_text(page.blocks);
    return true;
}

int post_ocr_page(const OcrClientCtx& ctx, const PageInput& page, int page_num, PageResult& result,
                  std::string& used_model, std::string& err) {
    json body = {{"image", "data:" + page.mime + ";base64," + page.base64}, {"page", page_num}};
    if (!ctx.language.empty()) body["language"] = ctx.language;
    const auto res = ctx.cli.Post("/v1/ocr", ctx.headers, body.dump(), "application/json");
    if (!res) {
        if (res.error() == httplib::Error::ExceedMaxPayloadSize) {
            err = "server response exceeded 16 MiB limit";
            return kExitFailed;
        }
        err = no_answer_text(res, ctx.base_url, 600);
        return exit_for_no_answer(res, port_of_url(ctx.base_url));
    }
    if (res->body.size() > kMaxOcrResponseBytes) {
        err = "server response exceeded 16 MiB limit";
        return kExitFailed;
    }
    if (res->status != 200) {
        err = format_http_error(res->body, res->status);
        return kExitFailed;
    }
    result.page = page_num;
    return parse_ocr_response(res->body, result, used_model, err) ? kExitOk : kExitFailed;
}

bool is_valid_base64(std::string_view s) {
    if (s.empty() || s.size() > kMaxPageImageB64) return false;
    return std::all_of(s.begin(), s.end(), [](char c) {
        const auto uc = static_cast<unsigned char>(c);
        return std::isalnum(uc) != 0 || c == '+' || c == '/' || c == '=';
    });
}

bool read_rendered_meta(const json& j, int requested_page, int& page_count_out, std::string& err) {
    int page = 0;
    int page_count = 0;
    if (!read_json_int(j, "page", page) || !read_json_int(j, "page_count", page_count) || page != requested_page ||
        page_count < page || page_count > kMaxPdfPages) {
        err = "tona-parse returned invalid page metadata";
        return false;
    }
    int width = 0;
    int height = 0;
    if (!read_json_int(j, "width", width) || !read_json_int(j, "height", height) || width < 1 ||
        width > kPdfRenderMaxDim || height < 1 || height > kPdfRenderMaxDim) {
        err = "tona-parse returned invalid rendered page dimensions";
        return false;
    }
    page_count_out = page_count;
    return true;
}

bool parse_rendered_page(const std::string& raw, int requested_page, PageInput& page_out, int& page_count_out,
                         std::string& err) {
    const json j = tona::safe_json_parse(raw);
    std::string kind;
    if (!j.is_object() || !read_json_string(j, "kind", kind) || kind != "pdf-render") {
        err = "tona-parse returned invalid pdf-render JSON";
        return false;
    }
    if (!read_rendered_meta(j, requested_page, page_count_out, err)) return false;
    std::string mime;
    std::string b64;
    if (!read_json_string(j, "image_mime", mime) || !read_json_string(j, "image_base64", b64) ||
        (mime != "image/png" && mime != "image/jpeg") || !is_valid_base64(b64)) {
        err = "tona-parse returned unsupported or invalid rendered image";
        return false;
    }
    page_out = {std::move(mime), std::move(b64)};
    return true;
}

bool render_single_pdf_page(const fs::path& parse_bin, const std::string& pdf_bytes, int page_num, PageInput& page_out,
                            int& page_count_out, std::string& err) {
    const std::vector<std::string> args = {
        "--kind", "pdf-render", "--page", std::to_string(page_num), "--max-dim", std::to_string(kPdfRenderMaxDim),
    };
    detail::ParseProcResult res;
    if (!detail::run_parse_proc(parse_bin, args, pdf_bytes, res, err)) return false;
    if (res.output_overflow) {
        err = "tona-parse output exceeded 4 MiB limit";
        return false;
    }
    if (res.timed_out) {
        err = "tona-parse timed out while rendering PDF page " + std::to_string(page_num);
        return false;
    }
    if (res.exit_code == detail::kParseExitSandbox) {
        err = "tona-parse refused to read PDF (no OS sandbox available on this system)";
        return false;
    }
    if (res.exit_code != 0) {
        const std::string detail_msg = top::sanitize_terminal_text(install::trim(res.stderr_data));
        err = "tona-parse failed to render PDF page " + std::to_string(page_num) + ": " +
              (detail_msg.empty() ? detail::describe_silent_parse_exit(res.exit_code) : detail_msg);
        return false;
    }
    return parse_rendered_page(res.stdout_data, page_num, page_out, page_count_out, err);
}

// One page at a time: a 2000-page scan held as base64 images would need several GB before the first request.
struct PageSource {
    std::string raw;
    std::string mime;
    fs::path parse_bin;
    bool pdf = false;
    int count = 1;  // known after the first PDF page is rendered
};

bool open_pdf_source(const Env& env, PageSource& src, std::string& err) {
    if (src.raw.size() > kMaxPdfInputBytes) {
        err = "PDF exceeds 50 MiB limit for tona-parse";
        return false;
    }
    const std::optional<fs::path> parse_bin = find_parse_binary(env);
    if (!parse_bin) {
        err = env.release ? "PDF OCR requires tona-parse (not found next to tona; reinstall or run tona update)"
                          : "PDF OCR requires tona-parse (not built yet; run just parse)";
        return false;
    }
    src.parse_bin = *parse_bin;
    src.pdf = true;
    return true;
}

bool fetch_page(PageSource& src, int page_num, PageInput& page, std::string& err) {
    if (!src.pdf) {
        page = {src.mime, base64_encode(src.raw)};
        return true;
    }
    int page_count = 0;
    if (!render_single_pdf_page(src.parse_bin, src.raw, page_num, page, page_count, err)) return false;
    if (page_num == 1) src.count = page_count;
    return true;
}

// A table cut by the page edge joins the table before it in every format, as it does in tona-app
void join_continued_tables(std::vector<PageResult>& pages) {
    for (size_t i = 1; i < pages.size(); ++i) {
        const TableJoin join = join_continued_table(pages[i - 1].blocks, pages[i].blocks);
        if (!join.joined) continue;
        pages[i - 1].markdown = blocks_to_markdown(pages[i - 1].blocks);
        pages[i].markdown = blocks_to_markdown(pages[i].blocks);
        pages[i - 1].text = blocks_to_text(pages[i - 1].blocks);
        pages[i].text = blocks_to_text(pages[i].blocks);
    }
}

std::string format_output(const OcrOptions& o, const std::string& model, const std::vector<PageResult>& pages) {
    if (o.format == "json") {
        json arr = json::array();
        for (const PageResult& p : pages)
            arr.push_back({{"page", p.page},
                           {"width", p.width},
                           {"height", p.height},
                           {"markdown", p.markdown},
                           {"text", p.text},
                           {"blocks", p.blocks}});
        json doc = {{"file", o.file}, {"model", model}, {"format", o.format}, {"pages", arr}};
        return doc.dump(2) + "\n";
    }
    std::string out;
    for (size_t i = 0; i < pages.size(); ++i) {
        if (i > 0) out += o.format == "markdown" ? "\n\n---\n\n" : "\n\n";
        out += o.format == "text" ? pages[i].text : pages[i].markdown;
    }
    if (!out.empty() && out.back() != '\n') out.push_back('\n');
    return out;
}

bool open_page_source(const Env& env, const OcrOptions& o, const std::string& mime, PageSource& src, std::string& err) {
    if (!read_file_bounded(o.file, src.raw, err)) return false;
    src.mime = mime;
    return mime != "application/pdf" || open_pdf_source(env, src, err);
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

bool is_regular_parse_file(const fs::path& p) {
    std::error_code ec;
    return !p.empty() && fs::is_regular_file(p, ec);
}

std::vector<fs::path> parse_candidate_paths(const Env& env, const fs::path& self_exe, const std::string& bin_name) {
    std::vector<fs::path> cands;
    if (const char* override_bin = tona::env::text("TONA_PARSE_BIN"); override_bin && *override_bin)
        cands.emplace_back(override_bin);
    const fs::path exe = self_exe.empty() ? fs::path(install::self_exe()) : self_exe;
    if (!exe.empty() && !exe.parent_path().empty()) cands.push_back(exe.parent_path() / bin_name);
    if (env.release && !env.root.empty()) cands.push_back(fs::path(env.root) / "current" / "bin" / bin_name);
    if (!env.release) {
        const std::string& base = !env.repo.empty() ? env.repo : env.root;
        if (!base.empty()) cands.push_back(fs::path(base) / "work" / "build" / "parse" / bin_name);
    }
    if (const std::optional<std::string> on_path = install::which("tona-parse"); on_path && !on_path->empty())
        cands.emplace_back(*on_path);
    return cands;
}

}  // namespace

std::optional<fs::path> find_parse_binary(const Env& env, const fs::path& self_exe) {
    const std::string bin_name = install::exe_name("tona-parse");
    for (const fs::path& p : parse_candidate_paths(env, self_exe, bin_name)) {
        if (is_regular_parse_file(p)) return p;
    }
    return std::nullopt;
}

int run_ocr(const std::vector<std::string>& args, const Env& env, Io& io) {
    OcrOptions o;
    std::string err;
    if (!parse_args(args, o, err)) {
        if (err == "help") return *io.out << command_usage("ocr"), kExitOk;
        return usage_error(*io.err, "ocr", err);
    }
    // A missing file is the first thing to tell: its type matters only once it is there
    std::error_code exists_ec;
    if (!fs::is_regular_file(o.file, exists_ec))
        return *io.err << "tona ocr: " << o.file << ": file not found or not readable\n", kExitFailed;
    const std::string mime = ocr_mime_for_path(o.file);
    if (mime.empty()) {
        *io.err << "tona ocr: unsupported file type '" << o.file
                << "' (supported: png, jpg, jpeg, webp, bmp, tif, tiff, pdf)\n";
        return kExitUsage;
    }
    PageSource source;
    if (!open_page_source(env, o, mime, source, err)) return *io.err << "tona ocr: " << err << "\n", kExitFailed;

    const std::string base_url = o.url.empty() ? env.url() : o.url;
    httplib::Client cli(base_url);
    cli.set_connection_timeout(5, 0);
    cli.set_read_timeout(600, 0);
    cli.set_payload_max_length(kMaxOcrResponseBytes);
    httplib::Headers headers;
    if (const std::string key = load_api_key_for_url(env, base_url); !key.empty())
        headers.emplace("Authorization", "Bearer " + key);
    const OcrClientCtx ctx{cli, headers, base_url, o.language};

    std::vector<PageResult> results;
    std::string used_model;
    for (int page_num = 1; page_num <= source.count; ++page_num) {
        PageInput page;
        if (!fetch_page(source, page_num, page, err)) return *io.err << "tona ocr: " << err << "\n", kExitFailed;
        PageResult result;
        const int rc = post_ocr_page(ctx, page, page_num, result, used_model, err);
        if (rc != kExitOk) return *io.err << "tona ocr: " << err << "\n", rc;
        results.push_back(std::move(result));
    }
    join_continued_tables(results);
    if (!write_ocr_output(o.out_path, format_output(o, used_model, results), io, err))
        return *io.err << "tona ocr: " << err << "\n", kExitFailed;
    return kExitOk;
}

}  // namespace tona::client
