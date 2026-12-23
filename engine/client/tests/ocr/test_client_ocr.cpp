// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for the `tona ocr` CLI command against a fake /v1/ocr server (argument parsing, base64/MIME,
// Markdown/text/JSON rendering, --out, server errors, and server-down handling).
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "client/commands/commands.h"
#include "client/commands/ocr_blocks.h"
#include "client/commands/ocr_cmd.h"
#include "client/commands/ocr_input.h"
#include "client/commands/ocr_parse_proc.h"
#include "client/tests/ocr/ocr_testkit.h"
#include "core/sys.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

using namespace tona::client;
using tona::test::ocr_block;
using tona::test::ocr_json_reply;
using tona::test::OcrCapture;
using tona::test::ScopedOcrServer;
using tona::test::write_text_file;
using tona::test::write_tiny_png;
using RunResult = tona::test::OcrRunResult;
namespace fs = std::filesystem;

namespace {

RunResult exec_cmd(const std::vector<std::string>& args, const Env& env) { return tona::test::exec_ocr_cmd(args, env); }

// The page of the fake server: a title, a paragraph that continues, a table (HTML in the block, a pipe table in the
// Markdown) and the page number
nlohmann::json sample_blocks() {
    return {ocr_block("title", "Invoice 2026-17"),
            ocr_block("text", "Thank you for your order."),
            ocr_block("text", "It ships on Monday.", true),
            ocr_block("table",
                      "<table><tr><th>Item</th><th>Qty</th></tr><tr><td>Widget &amp; Co</td><td>2</td></tr></table>"),
            ocr_block("image", ""),
            ocr_block("page_number", "1")};
}

constexpr std::string_view kSampleMarkdown =
    "# Invoice 2026-17\n\nThank you for your order. It ships on Monday.\n\n| Item | Qty |\n| --- | --- |\n| Widget & "
    "Co | 2 |";

std::string sample_reply(int page = 1) { return ocr_json_reply(std::string(kSampleMarkdown), sample_blocks(), page); }

void test_blocks_and_helpers() {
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

    EXPECT(
        table_html_to_text("<table><tr><th>Item</th><th>Qty</th></tr><tr><td>A &amp; B</td><td>2</td></tr></table>") ==
        "Item\tQty\nA & B\t2");
    EXPECT(table_html_to_text("<table><tr><td colspan=\"2\">x &lt; y</td><td>&#39;z&#39;</td></tr>") == "x < y\t'z'");
    EXPECT(table_html_to_text("").empty() && table_html_to_text("<table><tr><td>cut") == "cut");
    // Page furniture and unread blocks stay out; a continued paragraph joins; a table has tab-separated rows
    EXPECT(blocks_to_text(sample_blocks()) ==
           "Invoice 2026-17\n\nThank you for your order. It ships on Monday.\n\nItem\tQty\nWidget & Co\t2");
    EXPECT(blocks_to_text(nlohmann::json::array()).empty() && blocks_to_text(nlohmann::json::object()).empty());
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
                                                {"ocr", "a.png", "--language"},
                                                {"ocr", "a.png", "b.png"}})
        EXPECT(exec_cmd(bad, env).code == kExitUsage);
    // The file is looked for first: a missing .docx is "not found", an existing one "unsupported"
    const RunResult missing_docx = exec_cmd({"ocr", "/nonexistent/report.docx"}, env);
    EXPECT(missing_docx.code == kExitFailed && missing_docx.err.contains("file not found") &&
           !missing_docx.err.contains("unsupported"));
    const tona::test::TempDir notes_dir("ocr-bad-ext");
    const fs::path notes = notes_dir.path() / "notes.txt";
    std::ofstream(notes) << "text";
    const RunResult bad_ext = exec_cmd({"ocr", notes.string()}, env);
    EXPECT(bad_ext.code == kExitUsage && bad_ext.err.contains("unsupported file type"));
    const RunResult missing = exec_cmd({"ocr", "/nonexistent/scan.png"}, env);
    EXPECT(missing.code == kExitFailed && missing.err.contains("file not found"));
}

void check_ocr_error_responses(OcrCapture& cap, const fs::path& png_file, const Env& env) {
    // The messages of the route reach the user as they are, with no hint of ours added
    for (const auto& [status, message] : std::initializer_list<std::pair<int, const char*>>{
             {503, "No model for reading documents is installed. Run tona setup and tick Read scanned documents."},
             {413, "The image is too large."},
             {400, "The image could not be read."},
             {500, "internal error"}}) {
        cap.status = status;
        cap.error_msg = message;
        const RunResult r = exec_cmd({"ocr", png_file.string()}, env);
        EXPECT(r.code == kExitFailed && r.err == std::string("tona ocr: ") + message + "\n");
    }
    // Malformed server answers must fail cleanly without UB or uncaught exceptions
    cap.status = 200;
    for (const char* bad : {"{}", R"({"markdown":"x"})", R"({"markdown":"x","blocks":{}})",
                            R"({"markdown":"x","blocks":[null]})", R"({"markdown":"x","blocks":[{"type":"text"}]})",
                            R"({"markdown":"x","blocks":[{"type":1,"bbox":[0,0,1,1],"content":"a"}]})",
                            R"({"markdown":"x","blocks":[{"type":"text","bbox":[0,0,1],"content":"a"}]})",
                            R"({"markdown":42,"blocks":[]})", R"({"choices":[{"message":{"content":"x"}}]})"}) {
        cap.raw_response = bad;
        EXPECT(exec_cmd({"ocr", png_file.string()}, env).code == kExitFailed);
    }
    // Oversized HTTP response (> 16 MiB) must be rejected cleanly before JSON parsing
    cap.raw_response.assign((16ULL << 20) + 1024, 'a');
    const RunResult big = exec_cmd({"ocr", png_file.string()}, env);
    EXPECT(big.code == kExitFailed && big.err.contains("16 MiB"));
    cap.raw_response.clear();
}

void check_text_and_json_formats(const fs::path& png_file, const fs::path& out_file, const Env& env) {
    // text and json + --out formats
    const RunResult txt = exec_cmd({"ocr", png_file.string(), "--format", "text"}, env);
    EXPECT(txt.code == kExitOk && txt.out.contains("Thank you for your order. It ships on Monday."));
    EXPECT(txt.out.contains("Item\tQty\nWidget & Co\t2") && !txt.out.contains("<table>"));
    const RunResult jf = exec_cmd({"ocr", png_file.string(), "--format", "json", "--out", out_file.string()}, env);
    EXPECT(jf.code == kExitOk && jf.out.empty());
    std::ifstream in(out_file);
    const auto parsed = nlohmann::json::parse(std::string((std::istreambuf_iterator<char>(in)), {}), nullptr, false);
    EXPECT(parsed.is_object() && parsed["format"] == "json" && parsed["model"] == "mineru-2.5-pro");
    EXPECT(parsed["pages"].is_array() && parsed["pages"].size() == 1 && parsed["pages"][0]["page"] == 1);
    EXPECT(parsed["pages"][0]["markdown"] == std::string(kSampleMarkdown) && parsed["pages"][0]["width"] == 1191);
    EXPECT(parsed["pages"][0]["blocks"] == sample_blocks() && parsed["pages"][0]["blocks"][3]["type"] == "table");
}

void test_server_roundtrip_and_formats() {
    const tona::test::TempDir tmp("cli-ocr");
    const fs::path png_file = tmp.path() / "invoice.png";
    write_tiny_png(png_file);

    OcrCapture cap;
    cap.reply = sample_reply();
    ScopedOcrServer srv("127.0.0.1", [&](const httplib::Request& q, httplib::Response& r) { cap.handle(q, r); });
    Env env = Env::for_checkout(tmp.path().string());
    env.port = srv.port;
    const std::string url = "http://127.0.0.1:" + std::to_string(srv.port);

    // Default format: the Markdown of the server; the page and the language hint go with the image
    const RunResult md = exec_cmd({"ocr", png_file.string(), "--language", "de", "--url", url}, env);
    EXPECT(md.code == kExitOk && md.out == std::string(kSampleMarkdown) + "\n");
    EXPECT(cap.image.starts_with("data:image/png;base64,") && cap.page == 1 && cap.language == "de");
    EXPECT(exec_cmd({"ocr", png_file.string()}, env).code == kExitOk && cap.language.empty());

    check_text_and_json_formats(png_file, tmp.path() / "ocr.json", env);

    // The Granite DocLang format is gone, and says so
    const RunResult gone = exec_cmd({"ocr", png_file.string(), "--format", "doclang"}, env);
    EXPECT(gone.code == kExitUsage && gone.err.contains("doclang format is gone") &&
           gone.err.contains("--format json"));
    EXPECT(exec_cmd({"ocr", png_file.string(), "--model", "x"}, env).code == kExitUsage);

    // Empty file fails before sending request
    const fs::path empty_file = tmp.path() / "empty.png";
    std::ofstream(empty_file, std::ios::binary).close();
    const int before = cap.requests;
    EXPECT(exec_cmd({"ocr", empty_file.string()}, env).code == kExitFailed && cap.requests == before);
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
    cap.reply = sample_reply();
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
    rcap.reply = sample_reply();
    ScopedOcrServer remote("127.0.0.2", [&](const httplib::Request& q, httplib::Response& r) { rcap.handle(q, r); });
    if (remote.port > 0) {
        std::ofstream(env.conf) << "TONA_API_KEY_FILE=" << local_key.string() << "\n";
        const std::string rurl = "http://127.0.0.2:" + std::to_string(remote.port);
        EXPECT(exec_cmd({"ocr", png_file.string(), "--url", rurl}, env).code == kExitOk && rcap.auth.empty());
    }
#endif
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

    const std::wstring want_both(L"SYSTEMROOT=C:\\W\0LOCALAPPDATA=C:\\L\0\0", 35);
    EXPECT(detail::build_minimal_win_env_block(L"C:\\W", L"C:\\L") == want_both);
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

// Starts a real program through the launcher, in the AppContainer and the job (`cmd /c set` prints the child's
// environment). CreateProcessW fails with error 203 when the block has no LOCALAPPDATA.
void test_windows_confined_child_starts() {
    const fs::path cmd = fs::path(detail::read_systemroot_env()) / "System32" / "cmd.exe";
    tona::test::set_env("TONA_SECRET_TOKEN", "super-secret");
    detail::ParseProcResult res;
    std::string err;
    const bool started = detail::run_parse_proc(cmd, {"/c", "set"}, "", res, err);
    tona::test::unset_env("TONA_SECRET_TOKEN");
    if (!started) std::fprintf(stderr, "confined start failed: %s\n", err.c_str());
    EXPECT(started);
    if (!started) return;
    EXPECT(res.exit_code == 0 && !res.timed_out);
    EXPECT(res.stdout_data.contains("SYSTEMROOT=") || res.stdout_data.contains("SystemRoot="));
    EXPECT(!res.stdout_data.contains("TONA_SECRET_TOKEN") && !res.stdout_data.contains("super-secret"));
    // Windows moves LOCALAPPDATA into the container's own folder below the user's one.
    EXPECT(res.stdout_data.contains("LOCALAPPDATA=") && res.stdout_data.contains("Packages\\tona.parse.sandbox"));
    const std::string host = fs::path(detail::read_local_app_data_known_folder()).string();
    EXPECT(!host.empty() && !res.stdout_data.contains("LOCALAPPDATA=" + host + "\r\n"));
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
        const std::string text = "Page " + std::to_string(++calls);
        res.set_content(ocr_json_reply(text, nlohmann::json::array({ocr_block("text", text)}), calls),
                        "application/json");
    });
    env.port = srv.port;

    const RunResult md = exec_cmd({"ocr", pdf_file.string(), "--format", "markdown"}, env);
    EXPECT(md.code == kExitOk && calls == 2 && md.out.contains("Page 1\n\n---\n\nPage 2"));

    const RunResult jf = exec_cmd({"ocr", pdf_file.string(), "--format", "json"}, env);
    EXPECT(jf.code == kExitOk);
    const auto parsed = nlohmann::json::parse(jf.out, nullptr, false);
    EXPECT(parsed.is_object() && parsed["pages"].size() == 2 && parsed["pages"][1]["page"] == 2);
    EXPECT(parsed["pages"][1]["blocks"][0]["content"] == "Page 4" &&
           parsed["pages"][1]["text"] == "Page 4");  // calls 3 and 4

    // Sandbox refusal (exit code 3) surfaces a clear error
    write_parse_stub(stub, "#!/bin/sh\nexit 3\n");
    const RunResult nosbx = exec_cmd({"ocr", pdf_file.string()}, env);
    EXPECT(nosbx.code == kExitFailed && nosbx.err.contains("sandbox"));
    tona::test::set_env("PATH", old_path.c_str());
}

void test_pdf_pages_are_rendered_and_posted_one_at_a_time() {
    const tona::test::TempDir tmp("cli-ocr-pdf-stream");
    const fs::path pdf_file = tmp.path() / "scan.pdf";
    write_text_file(pdf_file, "%PDF-1.4\n%%EOF\n");
    const fs::path log = tmp.path() / "renders.log";
    const fs::path stub = tmp.path() / "work" / "build" / "parse" / "tona-parse";
    write_parse_stub(stub,
                     "#!/bin/sh\npage=1\n"
                     "while [ $# -gt 0 ]; do case \"$1\" in --page) page=\"$2\"; shift 2;; *) shift;; esac; done\n"
                     "echo \"$page\" >> '" +
                         log.string() +
                         "'\n"
                         "printf '{\"kind\":\"pdf-render\",\"page\":%s,\"page_count\":3,\"width\":100,\"height\":200,"
                         "\"image_mime\":\"image/png\",\"image_base64\":\"iVBORw0KGgo=\"}\\n' \"$page\"\n");
    Env env = Env::for_checkout(tmp.path().string());
    // Renders seen by the server at each request: all pages rendered up front would show 3 at the first request.
    std::vector<size_t> renders_at_request;
    ScopedOcrServer srv("127.0.0.1", [&](const httplib::Request&, httplib::Response& res) {
        std::ifstream in(log);
        renders_at_request.push_back(static_cast<size_t>(std::count(std::istreambuf_iterator<char>(in), {}, '\n')));
        res.set_content(ocr_json_reply("x", nlohmann::json::array({ocr_block("text", "x")})), "application/json");
    });
    env.port = srv.port;
    const RunResult r = exec_cmd({"ocr", pdf_file.string()}, env);
    EXPECT(r.code == kExitOk);
    EXPECT((renders_at_request == std::vector<size_t>{1, 2, 3}));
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
        test_blocks_and_helpers();
        test_usage_and_input_errors();
        test_server_roundtrip_and_formats();
        test_ocr_api_key_isolation_and_none();
        test_find_parse_binary();
        test_minimal_win_env_block();
#ifdef _WIN32
        test_windows_appcontainer_sandbox();
        test_windows_confined_child_starts();
#else
        test_pdf_multipage_via_tona_parse();
        test_pdf_pages_are_rendered_and_posted_one_at_a_time();
        test_pdf_render_error_paths();
#endif
    });
}
