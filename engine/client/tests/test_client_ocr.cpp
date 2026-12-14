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
#include "client/commands/ocr_parse_proc.h"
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

void expect_all_present(const std::string& hay, std::initializer_list<const char*> needles) {
    for (const char* n : needles) EXPECT(hay.contains(n));
}

void test_doclang_and_helpers() {
    for (const auto& [in, want] : std::initializer_list<std::pair<const char*, const char*>>{
             {"", ""}, {"f", "Zg=="}, {"fo", "Zm8="}, {"foo", "Zm9v"}, {"foobar", "Zm9vYmFy"}})
        EXPECT(base64_encode(in) == want);
    for (const auto& [p, mime] :
         std::initializer_list<std::pair<const char*, const char*>>{{"scan.PNG", "image/png"},
                                                                    {"photo.jpg", "image/jpeg"},
                                                                    {"photo.JPEG", "image/jpeg"},
                                                                    {"pic.webp", "image/webp"},
                                                                    {"pic.bmp", "image/bmp"},
                                                                    {"page.tif", "image/tiff"},
                                                                    {"page.tiff", "image/tiff"},
                                                                    {"doc.pdf", "application/pdf"},
                                                                    {"notes.txt", ""}})
        EXPECT(ocr_mime_for_path(p) == mime);

    const OcrPageText conv = convert_doclang(kSampleDoclang);
    expect_all_present(conv.markdown,
                       {"# Invoice & Receipt", "## Summary", "Customer: Alice <alice@example.com>", "- First item",
                        "```\ntotal = 42\n```", "$$\nE = mc^2\n$$", "| Item | Qty | Price |", "| --- | --- | --- |",
                        "| Widget \\| Pro | 2 | $10.00 |", "|  | Total | $20.00 |"});
    expect_all_present(conv.text, {"Invoice & Receipt", "Item\tQty\tPrice", "Widget | Pro\t2\t$10.00"});
    EXPECT(!conv.text.contains("<doctag>"));
    EXPECT(!conv.text.contains("<loc_10>"));

    // Plain-text fallback and heading level attribute + truncated tag recovery
    const OcrPageText plain = convert_doclang("Plain OCR output &quot;ok&quot;");
    EXPECT(plain.markdown == "Plain OCR output \"ok\"");
    EXPECT(plain.text == "Plain OCR output \"ok\"");
    const OcrPageText trunc = convert_doclang("<doclang><heading level=\"3\">Part 3</heading><text>Cut off");
    expect_all_present(trunc.markdown, {"### Part 3", "Cut off"});
}

void test_usage_and_input_errors() {
    EXPECT(is_command("ocr") && usage_text().contains("tona ocr"));
    Env env;
    env.port = 1;
    const RunResult help = exec_cmd({"ocr", "--help"}, env);
    EXPECT(help.code == kExitOk && help.out.contains("usage: tona ocr"));
    for (const std::vector<std::string>& bad : {std::vector<std::string>{"ocr"},
                                                {"ocr", "a.png", "--unknown"},
                                                {"ocr", "a.png", "--format", "docx"},
                                                {"ocr", "a.png", "--model"},
                                                {"ocr", "a.png", "b.png"}})
        EXPECT(exec_cmd(bad, env).code == kExitUsage);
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

std::string ocr_json_reply(const std::string& model, const std::string& content) {
    return nlohmann::json(
               {{"model", model},
                {"choices",
                 nlohmann::json::array({{{"index", 0}, {"message", {{"role", "assistant"}, {"content", content}}}}})}})
        .dump();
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
        res.set_content(ocr_json_reply(model.empty() ? "granite-docling-v2" : model, kSampleDoclang),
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

void test_server_roundtrip_and_formats() {
    const tona::test::TempDir tmp("cli-ocr");
    const fs::path png_file = tmp.path() / "invoice.png";
    write_tiny_png(png_file);

    OcrCapture cap;
    ScopedOcrServer srv("127.0.0.1", [&](const httplib::Request& q, httplib::Response& r) { cap.handle(q, r); });
    Env env = Env::for_checkout(tmp.path().string());
    env.port = srv.port;
    const std::string url = "http://127.0.0.1:" + std::to_string(srv.port);

    // Default format: markdown + --model + --url
    const RunResult md = exec_cmd({"ocr", png_file.string(), "--model", "granite-docling", "--url", url}, env);
    EXPECT(md.code == kExitOk && md.out.contains("# Invoice & Receipt") && md.out.contains("| Item | Qty | Price |"));
    EXPECT(cap.model == "granite-docling" && cap.prompt == "Convert this page to docling.");
    EXPECT(cap.image_url.starts_with("data:image/png;base64,"));

    // text, doclang, and json + --out formats
    const RunResult txt = exec_cmd({"ocr", png_file.string(), "--format", "text"}, env);
    EXPECT(txt.code == kExitOk && txt.out.contains("Invoice & Receipt") && txt.out.contains("Item\tQty\tPrice"));
    const RunResult raw = exec_cmd({"ocr", png_file.string(), "--format", "doclang"}, env);
    EXPECT(raw.code == kExitOk && raw.out.contains("<doctag>") && raw.out.contains("<otsl>"));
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

    srv.stop();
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

    OcrCapture cap;
    ScopedOcrServer srv("127.0.0.1", [&](const httplib::Request& q, httplib::Response& r) { cap.handle(q, r); });
    Env env = Env::for_checkout(tmp.path().string());
    env.port = srv.port;
    std::ofstream(env.conf) << "TONA_API_KEY_FILE=" << local_key.string() << "\n";
    tona::test::unset_env("TONA_API_KEY_FILE");

    // Loopback target receives local key
    EXPECT(exec_cmd({"ocr", png_file.string()}, env).code == kExitOk && cap.auth == "Bearer local-ocr-key");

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
    EXPECT(exec_cmd({"ocr", png_file.string()}, env).code == kExitOk && cap.auth == "Bearer remote-ocr-key");
    tona::test::unset_env("TONA_API_KEY_FILE");
    srv.stop();
#ifdef __linux__
    OcrCapture rcap;
    ScopedOcrServer remote("127.0.0.2", [&](const httplib::Request& q, httplib::Response& r) { rcap.handle(q, r); });
    if (remote.port > 0) {
        std::ofstream(env.conf) << "TONA_API_KEY_FILE=" << local_key.string() << "\n";
        const std::string rurl = "http://127.0.0.2:" + std::to_string(remote.port);
        EXPECT(exec_cmd({"ocr", png_file.string(), "--url", rurl}, env).code == kExitOk && rcap.auth.empty());
    }
#endif
}

void write_text_file(const fs::path& path, const std::string& body) {
    fs::create_directories(path.parent_path());
    std::ofstream f(path, std::ios::binary);
    f << body;
}

void test_find_parse_binary() {
    const tona::test::TempDir tmp("cli-ocr-find");
    const std::string bin_name = tona::install::exe_name("tona-parse");

    // 1. Sibling next to tona wins
    const fs::path bin_dir = tmp.path() / "sibling";
    const fs::path sibling = bin_dir / bin_name;
    write_text_file(sibling, "stub");
    Env env = Env::for_checkout((tmp.path() / "empty-repo").string());
    const auto found_sib = find_parse_binary(env, bin_dir / tona::install::exe_name("tona"));
    EXPECT(found_sib.has_value() && *found_sib == sibling);

    // 2. Checkout build layout (work/build/parse/tona-parse)
    const fs::path repo = tmp.path() / "repo";
    const fs::path built = repo / "work" / "build" / "parse" / bin_name;
    write_text_file(built, "stub");
    Env checkout_env = Env::for_checkout(repo.string());
    const auto found_built = find_parse_binary(checkout_env, tmp.path() / "missing" / "tona");
    EXPECT(found_built.has_value() && *found_built == built);

    // 3. Release install layout (current/bin/tona-parse)
    const fs::path rel_root = tmp.path() / "release";
    const fs::path rel_bin = rel_root / "current" / "bin" / bin_name;
    write_text_file(rel_bin, "stub");
    Env rel_env;
    rel_env.release = true;
    rel_env.root = rel_root.string();
    const auto found_rel = find_parse_binary(rel_env, tmp.path() / "missing" / "tona");
    EXPECT(found_rel.has_value() && *found_rel == rel_bin);
}

void test_minimal_win_env_block() {
    const std::wstring empty = detail::build_minimal_win_env_block(L"");
    EXPECT(empty.size() == 2 && empty[0] == L'\0' && empty[1] == L'\0');

    const std::wstring env = detail::build_minimal_win_env_block(L"C:\\Windows");
    const std::wstring want(L"SYSTEMROOT=C:\\Windows\0\0", 23);
    EXPECT(env == want);

    const std::wstring injected(L"C:\\Win\0EVIL=1", 13);
    const std::wstring safe = detail::build_minimal_win_env_block(injected);
    EXPECT(safe.size() == 2 && safe[0] == L'\0' && safe[1] == L'\0');
}

#ifdef _WIN32
void test_windows_appcontainer_sandbox() {
    const JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = detail::default_sandbox_job_limits();
    EXPECT(limits.BasicLimitInformation.ActiveProcessLimit == 1);
    EXPECT(limits.ProcessMemoryLimit == detail::kSandboxJobMemoryBytes);
    EXPECT(limits.BasicLimitInformation.PerProcessUserTimeLimit.QuadPart == 55LL * 10'000'000LL);
    const DWORD want_flags = JOB_OBJECT_LIMIT_PROCESS_TIME | JOB_OBJECT_LIMIT_ACTIVE_PROCESS |
                             JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION |
                             JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    EXPECT((limits.BasicLimitInformation.LimitFlags & want_flags) == want_flags);

    std::string err;
    detail::WinHandle job;
    EXPECT(detail::create_sandbox_job_object(job, err) && job.valid());

    detail::WinSid sid1;
    detail::WinSid sid2;
    EXPECT(detail::ensure_appcontainer_sid(sid1, err) && sid1.valid());
    EXPECT(detail::ensure_appcontainer_sid(sid2, err) && sid2.valid());
    EXPECT(EqualSid(sid1.get(), sid2.get()) != 0);

    const tona::test::TempDir tmp("cli-ocr-win-ac");
    const fs::path fake_bin = tmp.path() / "tona-parse.exe";
    write_text_file(fake_bin, "stub");
    EXPECT(detail::grant_appcontainer_read_exec(fake_bin, sid1.get(), err));

    detail::ParsePipesWin32 pipes;
    EXPECT(detail::open_parse_pipes_win32(pipes, err));
    SECURITY_CAPABILITIES sec_cap{};
    sec_cap.AppContainerSid = sid1.get();
    HANDLE inherit_handles[3] = {pipes.in_r.get(), pipes.out_w.get(), pipes.err_w.get()};
    detail::ProcThreadAttrList attrs;
    EXPECT(attrs.init(sec_cap, inherit_handles, err) && attrs.get() != nullptr);

    tona::test::set_env("TONA_SECRET_TOKEN", "super-secret");
    const std::wstring min_env = detail::build_minimal_win_env_block(detail::read_systemroot_env());
    tona::test::unset_env("TONA_SECRET_TOKEN");
    EXPECT(min_env.size() >= 2 && min_env[min_env.size() - 1] == L'\0' && min_env[min_env.size() - 2] == L'\0');
    EXPECT(!min_env.contains(L"TONA_SECRET_TOKEN"));
}
#else
void write_parse_stub(const fs::path& path, const std::string& body) {
    write_text_file(path, body);
    fs::permissions(path, fs::perms::owner_exec | fs::perms::owner_read | fs::perms::owner_write);
}

void test_pdf_multipage_via_tona_parse() {
    const tona::test::TempDir tmp("cli-ocr-pdf");
    const fs::path pdf_file = tmp.path() / "scan.pdf";
    write_text_file(pdf_file, "%PDF-1.4\n%%EOF\n");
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
        "#!/bin/sh\npage=1; kind=''\n"
        "while [ $# -gt 0 ]; do case \"$1\" in --kind) kind=\"$2\"; shift 2;; --page) page=\"$2\"; shift 2;; *) "
        "shift;; esac; done\n"
        "if [ \"$kind\" != 'pdf-render' ]; then printf 'bad kind\\n' >&2; exit 2; fi\n"
        "printf '{\"kind\":\"pdf-render\",\"page\":%s,\"page_count\":2,\"width\":100,\"height\":200,"
        "\"image_mime\":\"image/png\",\"image_base64\":\"iVBORw0KGgo=\",\"sandbox\":\"seccomp\"}\\n' \"$page\"\n");

    int calls = 0;
    ScopedOcrServer srv("127.0.0.1", [&](const httplib::Request&, httplib::Response& res) {
        const std::string content = "<doctag><text>Page " + std::to_string(++calls) + "</text></doctag>";
        res.set_content(ocr_json_reply("granite-docling-v2", content), "application/json");
    });
    env.port = srv.port;

    const RunResult md = exec_cmd({"ocr", pdf_file.string(), "--format", "markdown"}, env);
    EXPECT(md.code == kExitOk && calls == 2 && md.out.contains("Page 1\n\n---\n\nPage 2"));

    const RunResult jf = exec_cmd({"ocr", pdf_file.string(), "--format", "json"}, env);
    EXPECT(jf.code == kExitOk);
    const auto parsed = nlohmann::json::parse(jf.out, nullptr, false);
    EXPECT(parsed.is_object() && parsed["pages"].size() == 2 && parsed["pages"][1]["page"] == 2);

    // Sandbox refusal (exit code 3) surfaces a clear error
    write_parse_stub(stub, "#!/bin/sh\nexit 3\n");
    const RunResult nosbx = exec_cmd({"ocr", pdf_file.string()}, env);
    EXPECT(nosbx.code == kExitFailed && nosbx.err.contains("sandbox"));
    tona::test::set_env("PATH", old_path.c_str());
}

void test_pdf_render_error_paths() {
    const tona::test::TempDir tmp("cli-ocr-pdf-err");
    const fs::path pdf_file = tmp.path() / "bad.pdf";
    write_text_file(pdf_file, "%PDF-1.4\n%%EOF\n");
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
        test_minimal_win_env_block();
#ifdef _WIN32
        test_windows_appcontainer_sandbox();
#else
        test_pdf_multipage_via_tona_parse();
        test_pdf_render_error_paths();
#endif
    });
}
