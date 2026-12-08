// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for `tona ocr` CLI command and DocLang/OTSL converter (argument parsing, base64/MIME,
// Markdown/text/doclang/JSON rendering, --out, server errors, and server-down handling).
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "base/io/httplib_include.h"
#include "client/commands/commands.h"
#include "client/commands/ocr_doclang.h"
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

constexpr const char* kSampleDoclang =
    "<doctag>"
    "<title><loc_10><loc_20>Invoice &amp; Receipt</title>"
    "<section_header_level_2>Summary</section_header_level_2>"
    "<text>Customer: Alice &lt;alice@example.com&gt;</text>"
    "<unordered_list><list_item>First item</list_item><list_item>Second item</list_item></unordered_list>"
    "<code>total = 42</code>"
    "<formula>E = mc^2</formula>"
    "<otsl><ched>Item<ched>Qty<ched>Price<nl><fcel>Widget | "
    "Pro<fcel>2<fcel>$10.00<nl><ecel><fcel>Total<fcel>$20.00<nl></otsl>"
    "</doctag>";

void test_doclang_and_helpers() {
    EXPECT(base64_encode("").empty());
    EXPECT(base64_encode("f") == "Zg==");
    EXPECT(base64_encode("fo") == "Zm8=");
    EXPECT(base64_encode("foo") == "Zm9v");
    EXPECT(base64_encode("foobar") == "Zm9vYmFy");

    EXPECT(ocr_mime_for_path("scan.PNG") == "image/png");
    EXPECT(ocr_mime_for_path("photo.jpg") == "image/jpeg");
    EXPECT(ocr_mime_for_path("photo.JPEG") == "image/jpeg");
    EXPECT(ocr_mime_for_path("pic.webp") == "image/webp");
    EXPECT(ocr_mime_for_path("pic.bmp") == "image/bmp");
    EXPECT(ocr_mime_for_path("page.tif") == "image/tiff");
    EXPECT(ocr_mime_for_path("page.tiff") == "image/tiff");
    EXPECT(ocr_mime_for_path("doc.pdf") == "application/pdf");
    EXPECT(ocr_mime_for_path("notes.txt").empty());

    const OcrPageText conv = convert_doclang(kSampleDoclang);
    EXPECT(conv.markdown.contains("# Invoice & Receipt"));
    EXPECT(conv.markdown.contains("## Summary"));
    EXPECT(conv.markdown.contains("Customer: Alice <alice@example.com>"));
    EXPECT(conv.markdown.contains("- First item"));
    EXPECT(conv.markdown.contains("```\ntotal = 42\n```"));
    EXPECT(conv.markdown.contains("$$\nE = mc^2\n$$"));
    EXPECT(conv.markdown.contains("| Item | Qty | Price |"));
    EXPECT(conv.markdown.contains("| --- | --- | --- |"));
    EXPECT(conv.markdown.contains("| Widget \\| Pro | 2 | $10.00 |"));
    EXPECT(conv.markdown.contains("|  | Total | $20.00 |"));

    EXPECT(conv.text.contains("Invoice & Receipt"));
    EXPECT(conv.text.contains("Item\tQty\tPrice"));
    EXPECT(conv.text.contains("Widget | Pro\t2\t$10.00"));
    EXPECT(!conv.text.contains("<doctag>") && !conv.text.contains("<loc_10>"));

    // Plain-text fallback and heading level attribute + truncated tag recovery
    const OcrPageText plain = convert_doclang("Plain OCR output &quot;ok&quot;");
    EXPECT(plain.markdown == "Plain OCR output \"ok\"" && plain.text == "Plain OCR output \"ok\"");
    const OcrPageText trunc = convert_doclang("<doclang><heading level=\"3\">Part 3</heading><text>Cut off");
    EXPECT(trunc.markdown.contains("### Part 3") && trunc.markdown.contains("Cut off"));
}

void test_usage_and_input_errors() {
    EXPECT(is_command("ocr"));
    EXPECT(usage_text().contains("tona ocr"));
    Env env;
    env.port = 1;

    const RunResult help = exec_cmd({"ocr", "--help"}, env);
    EXPECT(help.code == kExitOk && help.out.contains("usage: tona ocr"));

    EXPECT(exec_cmd({"ocr"}, env).code == kExitUsage);
    EXPECT(exec_cmd({"ocr", "a.png", "--unknown"}, env).code == kExitUsage);
    EXPECT(exec_cmd({"ocr", "a.png", "--format", "docx"}, env).code == kExitUsage);
    EXPECT(exec_cmd({"ocr", "a.png", "--model"}, env).code == kExitUsage);
    EXPECT(exec_cmd({"ocr", "a.png", "b.png"}, env).code == kExitUsage);

    const RunResult bad_ext = exec_cmd({"ocr", "notes.txt"}, env);
    EXPECT(bad_ext.code == kExitUsage && bad_ext.err.contains("unsupported file type"));

    const RunResult missing = exec_cmd({"ocr", "/nonexistent/scan.png"}, env);
    EXPECT(missing.code == kExitFailed && missing.err.contains("file not found"));
}

struct OcrCapture {
    std::string model, prompt, image_url, auth;
    int status = 200;
    std::string error_msg;
    bool bad_json = false;

    void handle(const httplib::Request& req, httplib::Response& res) {
        auth = req.get_header_value("Authorization");
        if (status != 200) {
            res.status = status;
            res.set_content(nlohmann::json({{"error", {{"message", error_msg}}}}).dump(), "application/json");
            return;
        }
        if (bad_json) {
            res.set_content("{}", "application/json");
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
        res.set_content(
            nlohmann::json(
                {{"model", model.empty() ? "granite-docling-v2" : model},
                 {"choices", nlohmann::json::array(
                                 {{{"index", 0}, {"message", {{"role", "assistant"}, {"content", kSampleDoclang}}}}})}})
                .dump(),
            "application/json");
    }
};

void test_server_roundtrip_and_formats() {
    const tona::test::TempDir tmp("cli-ocr");
    const fs::path png_file = tmp.path() / "invoice.png";
    {
        std::ofstream f(png_file, std::ios::binary);
        static constexpr unsigned char kPng[] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
        f.write(reinterpret_cast<const char*>(kPng), sizeof(kPng));
    }

    httplib::Server svr;
    OcrCapture cap;
    svr.Post("/v1/chat/completions",
             [&](const httplib::Request& req, httplib::Response& res) { cap.handle(req, res); });
    const int port = svr.bind_to_any_port("127.0.0.1");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    Env env = Env::for_checkout(tmp.path().string());
    env.port = port;
    const std::string url = "http://127.0.0.1:" + std::to_string(port);

    // Default format: markdown + --model + --url
    const RunResult md = exec_cmd({"ocr", png_file.string(), "--model", "granite-docling", "--url", url}, env);
    EXPECT(md.code == kExitOk);
    EXPECT(md.out.contains("# Invoice & Receipt") && md.out.contains("| Item | Qty | Price |"));
    EXPECT(cap.model == "granite-docling");
    EXPECT(cap.prompt == "Convert this page to docling.");
    EXPECT(cap.image_url.starts_with("data:image/png;base64,"));

    // text format
    const RunResult txt = exec_cmd({"ocr", png_file.string(), "--format", "text"}, env);
    EXPECT(txt.code == kExitOk && txt.out.contains("Invoice & Receipt") && txt.out.contains("Item\tQty\tPrice"));

    // doclang raw format
    const RunResult raw = exec_cmd({"ocr", png_file.string(), "--format", "doclang"}, env);
    EXPECT(raw.code == kExitOk && raw.out.contains("<doctag>") && raw.out.contains("<otsl>"));

    // json format + --out FILE
    const fs::path out_file = tmp.path() / "ocr.json";
    const RunResult jf = exec_cmd({"ocr", png_file.string(), "--format", "json", "--out", out_file.string()}, env);
    EXPECT(jf.code == kExitOk && jf.out.empty());
    std::ifstream in(out_file);
    const auto parsed = nlohmann::json::parse(std::string((std::istreambuf_iterator<char>(in)), {}), nullptr, false);
    EXPECT(parsed.is_object() && parsed["format"] == "json" && parsed["model"] == "granite-docling-v2");
    EXPECT(parsed["pages"].is_array() && parsed["pages"].size() == 1 && parsed["pages"][0]["page"] == 1);
    EXPECT(parsed["pages"][0]["markdown"].get<std::string>().contains("# Invoice & Receipt"));
    EXPECT(parsed["pages"][0]["doclang"].get<std::string>().contains("<doctag>"));

    // Empty file fails before sending request
    const fs::path empty_file = tmp.path() / "empty.png";
    {
        std::ofstream ef(empty_file, std::ios::binary);
    }
    EXPECT(exec_cmd({"ocr", empty_file.string()}, env).code == kExitFailed);

    // HTTP 400 (non-vision model) includes actionable vision model hint
    cap.status = 400;
    cap.error_msg = "model does not support image input";
    const RunResult no_vis = exec_cmd({"ocr", png_file.string()}, env);
    EXPECT(no_vis.code == kExitFailed && no_vis.err.contains("image input") && no_vis.err.contains("granite-docling"));

    // HTTP 500 server error
    cap.status = 500;
    cap.error_msg = "internal error";
    const RunResult srv500 = exec_cmd({"ocr", png_file.string()}, env);
    EXPECT(srv500.code == kExitFailed && srv500.err.contains("internal error"));

    // Malformed server response
    cap.status = 200;
    cap.bad_json = true;
    EXPECT(exec_cmd({"ocr", png_file.string()}, env).code == kExitFailed);

    svr.stop();
    th.join();

    // Server down -> kExitServerDown with `tona start` hint
    const RunResult down = exec_cmd({"ocr", png_file.string()}, env);
    EXPECT(down.code == kExitServerDown && down.err.contains("tona start"));
}

#ifndef _WIN32
void test_pdf_multipage_and_missing_pdftoppm() {
    const tona::test::TempDir tmp("cli-ocr-pdf");
    const fs::path pdf_file = tmp.path() / "scan.pdf";
    {
        std::ofstream f(pdf_file, std::ios::binary);
        f << "%PDF-1.4\n%%EOF\n";
    }
    const char* old_path_raw = std::getenv("PATH");
    const std::string old_path = old_path_raw ? old_path_raw : "";

    // Missing pdftoppm -> clear actionable hint
    const fs::path empty_bin = tmp.path() / "empty-bin";
    fs::create_directories(empty_bin);
    tona::test::set_env("PATH", empty_bin.string().c_str());
    Env env = Env::for_checkout(tmp.path().string());
    env.port = 1;
    const RunResult no_poppler = exec_cmd({"ocr", pdf_file.string()}, env);
    EXPECT(no_poppler.code == kExitFailed && no_poppler.err.contains("pdftoppm"));

    // Stub pdftoppm generating 2 pages (out-of-order filenames page-2.png and page-1.png)
    const fs::path fake_bin = tmp.path() / "bin";
    fs::create_directories(fake_bin);
    const fs::path stub = fake_bin / "pdftoppm";
    {
        std::ofstream sf(stub);
        sf << "#!/bin/sh\n"
              "prefix=\"$5\"\n"
              "printf '\\211PNG\\r\\n\\032\\n' > \"${prefix}-2.png\"\n"
              "printf '\\211PNG\\r\\n\\032\\n' > \"${prefix}-1.png\"\n";
    }
    fs::permissions(stub, fs::perms::owner_exec | fs::perms::owner_read | fs::perms::owner_write);
    tona::test::set_env("PATH", (fake_bin.string() + ":" + old_path).c_str());

    httplib::Server svr;
    int calls = 0;
    svr.Post("/v1/chat/completions", [&](const httplib::Request&, httplib::Response& res) {
        const int n = ++calls;
        const std::string content = "<doctag><text>Page " + std::to_string(n) + "</text></doctag>";
        res.set_content(
            nlohmann::json(
                {{"model", "granite-docling-v2"},
                 {"choices",
                  nlohmann::json::array({{{"index", 0}, {"message", {{"role", "assistant"}, {"content", content}}}}})}})
                .dump(),
            "application/json");
    });
    const int port = svr.bind_to_any_port("127.0.0.1");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();
    env.port = port;

    const RunResult md = exec_cmd({"ocr", pdf_file.string(), "--format", "markdown"}, env);
    EXPECT(md.code == kExitOk && calls == 2);
    EXPECT(md.out.contains("Page 1\n\n---\n\nPage 2"));

    const RunResult jf = exec_cmd({"ocr", pdf_file.string(), "--format", "json"}, env);
    EXPECT(jf.code == kExitOk);
    const auto parsed = nlohmann::json::parse(jf.out, nullptr, false);
    EXPECT(parsed.is_object() && parsed["pages"].size() == 2 && parsed["pages"][1]["page"] == 2);

    svr.stop();
    th.join();
    tona::test::set_env("PATH", old_path.c_str());
}
#endif

}  // namespace

int main() {
    return tona::test::run("test_client_ocr", [] {
        test_doclang_and_helpers();
        test_usage_and_input_errors();
        test_server_roundtrip_and_formats();
#ifndef _WIN32
        test_pdf_multipage_and_missing_pdftoppm();
#endif
    });
}
