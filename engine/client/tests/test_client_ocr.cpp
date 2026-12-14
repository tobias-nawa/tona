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
#include "client/commands/ocr_cmd.h"
#include "client/commands/ocr_doclang.h"
#include "core/sys.h"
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

void write_tiny_png(const fs::path& path) {
    std::ofstream f(path, std::ios::binary);
    static constexpr unsigned char kPng[] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    f.write(reinterpret_cast<const char*>(kPng), sizeof(kPng));
}

struct OcrCapture {
    std::string model, prompt, image_url, auth, raw_response;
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
        res.set_content(
            nlohmann::json(
                {{"model", model.empty() ? "granite-docling-v2" : model},
                 {"choices", nlohmann::json::array(
                                 {{{"index", 0}, {"message", {{"role", "assistant"}, {"content", kSampleDoclang}}}}})}})
                .dump(),
            "application/json");
    }
};

void check_ocr_error_responses(OcrCapture& cap, const fs::path& png_file, const Env& env) {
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
    // Malformed server responses must fail cleanly without UB or uncaught exceptions
    cap.status = 200;
    for (const char* bad : {"{}", R"({"choices":[{}]})", R"({"choices":[null]})", R"({"choices":[{"message":null}]})",
                            R"({"choices":[{"message":{"content":42}}]})"}) {
        cap.raw_response = bad;
        EXPECT(exec_cmd({"ocr", png_file.string()}, env).code == kExitFailed);
    }
    cap.raw_response.clear();
}

void test_server_roundtrip_and_formats() {
    const tona::test::TempDir tmp("cli-ocr");
    const fs::path png_file = tmp.path() / "invoice.png";
    write_tiny_png(png_file);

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
    std::ofstream(empty_file, std::ios::binary).close();
    EXPECT(exec_cmd({"ocr", empty_file.string()}, env).code == kExitFailed);
    check_ocr_error_responses(cap, png_file, env);

    svr.stop();
    th.join();

    // Server down -> kExitServerDown with `tona start` hint
    const RunResult down = exec_cmd({"ocr", png_file.string()}, env);
    EXPECT(down.code == kExitServerDown && down.err.contains("tona start"));
}

void test_ocr_api_key_isolation_and_none() {
    const tona::test::TempDir tmp("cli-ocr-auth");
    const fs::path png_file = tmp.path() / "doc.png";
    write_tiny_png(png_file);
    const fs::path local_key = tmp.path() / "local.key";
    const fs::path remote_key = tmp.path() / "remote.key";
    std::ofstream(local_key) << "local-ocr-key\n";
    std::ofstream(remote_key) << "remote-ocr-key\n";
    fs::create_directories(tmp.path() / "work");

    httplib::Server svr;
    OcrCapture cap;
    svr.Post("/v1/chat/completions",
             [&](const httplib::Request& req, httplib::Response& res) { cap.handle(req, res); });
    const int port = svr.bind_to_any_port("127.0.0.1");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    Env env = Env::for_checkout(tmp.path().string());
    env.port = port;
    std::ofstream(env.conf) << "TONA_API_KEY_FILE=" << local_key.string() << "\n";
    tona::test::unset_env("TONA_API_KEY_FILE");

    // Loopback target receives local key
    EXPECT(exec_cmd({"ocr", png_file.string()}, env).code == kExitOk);
    EXPECT(cap.auth == "Bearer local-ocr-key");

    // TONA_API_KEY_FILE=none never reads ./none from CWD
    const fs::path prev_cwd = fs::current_path();
    std::ofstream(tmp.path() / "none") << "trap-key\n";
    fs::current_path(tmp.path());
    tona::test::set_env("TONA_API_KEY_FILE", "none");
    cap.auth.clear();
    const RunResult none_res = exec_cmd({"ocr", png_file.string()}, env);
    fs::current_path(prev_cwd);
    tona::test::unset_env("TONA_API_KEY_FILE");
    EXPECT(none_res.code == kExitOk && cap.auth.empty());

    // Explicit env TONA_API_KEY_FILE overrides TONA_API_KEY_FILE=none in tona.conf
    std::ofstream(env.conf) << "TONA_API_KEY_FILE=none\n";
    tona::test::set_env("TONA_API_KEY_FILE", remote_key.string().c_str());
    cap.auth.clear();
    EXPECT(exec_cmd({"ocr", png_file.string()}, env).code == kExitOk);
    EXPECT(cap.auth == "Bearer remote-ocr-key");
    tona::test::unset_env("TONA_API_KEY_FILE");

    svr.stop();
    th.join();
#ifdef __linux__
    httplib::Server remote_svr;
    OcrCapture rcap;
    remote_svr.Post("/v1/chat/completions",
                    [&](const httplib::Request& req, httplib::Response& res) { rcap.handle(req, res); });
    if (const int rport = remote_svr.bind_to_any_port("127.0.0.2"); rport > 0) {
        std::thread rth([&] { remote_svr.listen_after_bind(); });
        remote_svr.wait_until_ready();
        std::ofstream(env.conf) << "TONA_API_KEY_FILE=" << local_key.string() << "\n";
        const std::string rurl = "http://127.0.0.2:" + std::to_string(rport);
        EXPECT(exec_cmd({"ocr", png_file.string(), "--url", rurl}, env).code == kExitOk && rcap.auth.empty());
        remote_svr.stop();
        rth.join();
    }
#endif
}

void test_find_parse_binary() {
    const tona::test::TempDir tmp("cli-ocr-find");
    const std::string bin_name = tona::install::exe_name("tona-parse");

    // 1. Sibling next to tona wins
    const fs::path bin_dir = tmp.path() / "sibling";
    fs::create_directories(bin_dir);
    const fs::path sibling = bin_dir / bin_name;
    {
        std::ofstream f(sibling);
        f << "stub";
    }
    Env env = Env::for_checkout((tmp.path() / "empty-repo").string());
    const auto found_sib = find_parse_binary(env, bin_dir / tona::install::exe_name("tona"));
    EXPECT(found_sib.has_value() && *found_sib == sibling);

    // 2. Checkout build layout (work/build/parse/tona-parse)
    const fs::path repo = tmp.path() / "repo";
    const fs::path built = repo / "work" / "build" / "parse" / bin_name;
    fs::create_directories(built.parent_path());
    {
        std::ofstream f(built);
        f << "stub";
    }
    Env checkout_env = Env::for_checkout(repo.string());
    const auto found_built = find_parse_binary(checkout_env, tmp.path() / "missing" / "tona");
    EXPECT(found_built.has_value() && *found_built == built);

    // 3. Release install layout (current/bin/tona-parse)
    const fs::path rel_root = tmp.path() / "release";
    const fs::path rel_bin = rel_root / "current" / "bin" / bin_name;
    fs::create_directories(rel_bin.parent_path());
    {
        std::ofstream f(rel_bin);
        f << "stub";
    }
    Env rel_env;
    rel_env.release = true;
    rel_env.root = rel_root.string();
    const auto found_rel = find_parse_binary(rel_env, tmp.path() / "missing" / "tona");
    EXPECT(found_rel.has_value() && *found_rel == rel_bin);
}

#ifndef _WIN32
void write_parse_stub(const fs::path& path, const std::string& body) {
    fs::create_directories(path.parent_path());
    {
        std::ofstream sf(path);
        sf << body;
    }
    fs::permissions(path, fs::perms::owner_exec | fs::perms::owner_read | fs::perms::owner_write);
}

void test_pdf_multipage_via_tona_parse() {
    const tona::test::TempDir tmp("cli-ocr-pdf");
    const fs::path pdf_file = tmp.path() / "scan.pdf";
    {
        std::ofstream f(pdf_file, std::ios::binary);
        f << "%PDF-1.4\n%%EOF\n";
    }
    const char* old_path_raw = std::getenv("PATH");
    const std::string old_path = old_path_raw ? old_path_raw : "";

    // Missing tona-parse -> clear actionable hint (never mentions pdftoppm)
    const fs::path empty_bin = tmp.path() / "empty-bin";
    fs::create_directories(empty_bin);
    tona::test::set_env("PATH", empty_bin.string().c_str());
    Env env = Env::for_checkout(tmp.path().string());
    env.port = 1;
    const RunResult missing = exec_cmd({"ocr", pdf_file.string()}, env);
    EXPECT(missing.code == kExitFailed && missing.err.contains("tona-parse") && !missing.err.contains("pdftoppm"));

    // Stub tona-parse in checkout build dir using POSIX sh builtins only (runs with empty env)
    const fs::path stub = tmp.path() / "work" / "build" / "parse" / "tona-parse";
    write_parse_stub(
        stub,
        "#!/bin/sh\n"
        "page=1\n"
        "kind=''\n"
        "while [ $# -gt 0 ]; do\n"
        "  case \"$1\" in\n"
        "    --kind) kind=\"$2\"; shift 2 ;;\n"
        "    --page) page=\"$2\"; shift 2 ;;\n"
        "    *) shift ;;\n"
        "  esac\n"
        "done\n"
        "if [ \"$kind\" != 'pdf-render' ]; then\n"
        "  printf 'bad kind\\n' >&2\n"
        "  exit 2\n"
        "fi\n"
        "printf '{\"kind\":\"pdf-render\",\"page\":%s,\"page_count\":2,\"width\":100,\"height\":200,"
        "\"image_mime\":\"image/png\",\"image_base64\":\"iVBORw0KGgo=\",\"sandbox\":\"seccomp\"}\\n' \"$page\"\n");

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

    // Sandbox refusal (exit code 3) surfaces a clear error
    write_parse_stub(stub, "#!/bin/sh\nexit 3\n");
    const RunResult nosbx = exec_cmd({"ocr", pdf_file.string()}, env);
    EXPECT(nosbx.code == kExitFailed && nosbx.err.contains("sandbox"));

    svr.stop();
    th.join();
    tona::test::set_env("PATH", old_path.c_str());
}

void test_pdf_render_error_paths() {
    const tona::test::TempDir tmp("cli-ocr-pdf-err");
    const fs::path pdf_file = tmp.path() / "bad.pdf";
    {
        std::ofstream f(pdf_file, std::ios::binary);
        f << "%PDF-1.4\n%%EOF\n";
    }
    const fs::path stub = tmp.path() / "work" / "build" / "parse" / "tona-parse";
    Env env = Env::for_checkout(tmp.path().string());
    env.port = 1;

    // 1-4. Invalid JSON, wrong types/nulls, out-of-range integers, mismatched page, bad dimensions, bad image
    const std::pair<const char*, const char*> bad_json_cases[] = {
        {R"({"kind":"other"})", "invalid pdf-render JSON"},
        {R"({"kind":null})", "invalid pdf-render JSON"},
        {R"({"kind":"pdf-render","page":2,"page_count":1})", "page"},
        {R"({"kind":"pdf-render","page":"1","page_count":1})", "page"},
        {R"({"kind":"pdf-render","page":9999999999999,"page_count":1})", "page"},
        {R"({"kind":"pdf-render","page":-9999999999999,"page_count":1})", "page"},
        {R"({"kind":"pdf-render","page":-1,"page_count":1})", "page"},
        {R"({"kind":"pdf-render","page":1,"page_count":1,"width":0,"height":0})", "dimensions"},
        {R"({"kind":"pdf-render","page":1,"page_count":1,"width":"10","height":10})", "dimensions"},
        {R"({"kind":"pdf-render","page":1,"page_count":1,"width":10,"height":10,"image_mime":"image/gif","image_base64":"!!!"})",
         "rendered image"},
        {R"({"kind":"pdf-render","page":1,"page_count":1,"width":10,"height":10,"image_mime":null,"image_base64":123})",
         "rendered image"},
    };
    for (const auto& [payload, want_err] : bad_json_cases) {
        write_parse_stub(stub, std::string("#!/bin/sh\nprintf '%s\\n' '") + payload + "'\n");
        const RunResult r = exec_cmd({"ocr", pdf_file.string()}, env);
        EXPECT(r.code == kExitFailed && r.err.contains(want_err));
    }

    // 5. Non-zero exit with stderr detail and empty stderr fallback
    write_parse_stub(stub, "#!/bin/sh\nprintf 'corrupt pdf\\n' >&2\nexit 1\n");
    const RunResult with_err = exec_cmd({"ocr", pdf_file.string()}, env);
    EXPECT(with_err.code == kExitFailed && with_err.err.contains("corrupt pdf"));

    write_parse_stub(stub, "#!/bin/sh\nexit 2\n");
    const RunResult no_err = exec_cmd({"ocr", pdf_file.string()}, env);
    EXPECT(no_err.code == kExitFailed && no_err.err.contains("failed to render PDF page 1"));

    // 6. Output cap overflow (> 4 MiB stdout)
    write_parse_stub(stub, "#!/bin/sh\n/usr/bin/head -c 4250000 /dev/zero | /usr/bin/tr '\\0' 'a'\n");
    const RunResult overflow = exec_cmd({"ocr", pdf_file.string()}, env);
    EXPECT(overflow.code == kExitFailed && overflow.err.contains("4 MiB"));
}
#endif

}  // namespace

int main() {
    return tona::test::run("test_client_ocr", [] {
        test_doclang_and_helpers();
        test_usage_and_input_errors();
        test_server_roundtrip_and_formats();
        test_ocr_api_key_isolation_and_none();
        test_find_parse_binary();
#ifndef _WIN32
        test_pdf_multipage_via_tona_parse();
        test_pdf_render_error_paths();
#endif
    });
}
