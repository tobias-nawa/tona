// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The licence of a model before its download and next to its files: the screen text per licence class, the refusal of
// a gated repository (401 and 403), the bearer token that never leaves the first origin, and the stored text.
#include <filesystem>
#include <fstream>
#include <string>

#include "core/catalog.h"
#include "core/release/licence.h"
#include "core/release/model_fetch.h"
#include "testing/test_support.h"
#include "update/fetch.h"
#include "update/tests/update_testkit.h"

namespace fs = std::filesystem;
namespace in = tona::install;
using namespace tona::test;

namespace {

std::string slurp(const fs::path& p) { return tona::test::read_file(p.string()); }

bool has(const std::string& text, const std::string& part) { return text.contains(part); }

in::CatalogEntry tiny_entry(const std::string& body) {
    tona::update::Sha256 h;
    h.update(body.data(), body.size());
    const auto d = h.finish();
    in::CatalogEntry e;
    e.id = "tiny", e.kind = "model", e.repo = "org/tiny", e.revision = std::string(40, 'a');
    e.license = "MIT (read on the card)";
    e.files = {{"tiny.gguf", body.size(), tona::update::to_hex(d.data(), d.size()), "", "", ""}};
    return e;
}

std::string file_url(const in::CatalogEntry& e) { return "/org/tiny/resolve/" + e.revision + "/tiny.gguf"; }

in::ModelSource source_of(const TestServer& s, const std::string& token) {
    in::ModelSource src;
    src.base = "http://127.0.0.1:" + std::to_string(s.port());
    src.fetch.allow_http_loopback = true;
    src.fetch.connect_seconds = 3;
    src.fetch.read_seconds = 5;
    src.attempts = 3;
    src.token = token;
    return src;
}

// One line per class of licence: what the screen says before the download
void test_screen_text_per_class() {
    const in::CatalogEntry* coder = in::find_entry("coder-iq1_m");
    EXPECT(coder != nullptr);
    if (!coder) return;
    const in::LicenceInfo qwen = in::licence_of(*coder);  // custom licence with a condition
    EXPECT(qwen.name == "Qwen Community License 1.0" && qwen.url.starts_with("https://") && !qwen.note.empty());
    const std::vector<std::string> lines = in::licence_lines(qwen);
    EXPECT(lines.size() == 3 && lines[0] == "License: Qwen Community License 1.0" &&
           lines[2].starts_with("Condition: "));
    const in::LicenceInfo mit = in::licence_of(*in::find_entry("ornith-1.5-35b-a3b"));  // no condition: no line
    EXPECT(mit.name == "MIT" && mit.note.empty() && in::licence_lines(mit).size() == 2);
    const in::LicenceInfo nc{"CC-BY-NC-4.0", "https://creativecommons.org/licenses/by-nc/4.0/legalcode",
                             "Non-commercial use only.", ""};
    EXPECT(in::licence_lines(nc).back() == "Condition: Non-commercial use only.");
    const auto rows = in::licence_rows(nc);
    EXPECT(rows.size() == 3 && rows[0].first == "License" && rows[1].first == "Text" && rows[2].first == "Condition");
    // a model outside the offer data: the catalog line and the model page, and a plain word when nothing is stated
    in::CatalogEntry other = tiny_entry("x");
    const in::LicenceInfo fallback = in::licence_of(other);
    EXPECT(fallback.name == "MIT" && fallback.url == "https://huggingface.co/org/tiny");
    other.license.clear();
    EXPECT(in::licence_of(other).name == "not stated" && !in::licence_of(other).note.empty());
}

void test_licences_to_download() {
    in::Settings s;
    s.model = "coder-iq1_m", s.drafter = "none";
    const auto v = in::licences_to_download(s, "");
    EXPECT(v.size() == 1 && v[0].models == "Qwen3.8 Flash Next Coder" &&
           v[0].info.name == "Qwen Community License 1.0");
    const auto none = in::licences_to_download(s, "/nonexistent-dir-for-test");
    EXPECT(none.size() == 1);  // nothing is there: everything is downloaded
}

void test_gated_download(const fs::path& dir) {
    for (const int status : {401, 403}) {
        const in::CatalogEntry e = tiny_entry("body");
        TestServer srv;
        Route r;
        r.status = status;
        srv.set(file_url(e), r);
        const std::string models = (dir / ("gated" + std::to_string(status))).string();
        const std::string err = in::fetch_model(e, models, source_of(srv, ""), "", [](const std::string&) {});
        EXPECT(has(err, "HTTP " + std::to_string(status)) && has(err, "HF_TOKEN") && has(err, "accept them there"));
        EXPECT(has(err, "http://127.0.0.1:" + std::to_string(srv.port()) + "/org/tiny"));  // the model page
        EXPECT(has(err, "never accepts a licence for you") && !has(err, "token you set"));
        EXPECT(srv.hits(file_url(e)) == 1);  // not retried: asking again does not change the answer
        const std::string with = in::fetch_model(e, models, source_of(srv, "secret"), "", [](const std::string&) {});
        EXPECT(has(with, "token you set was refused"));
        EXPECT(srv.last_headers().at("Authorization") == "Bearer secret");
        EXPECT(!has(with, "secret"));  // the token never appears in a message
    }
}

// last_headers() returns a copy: look at one copy, never compare iterators of two
bool sent_token(TestServer& s) { return s.last_headers().contains("Authorization"); }

// The bearer token goes to the first address only: not to the target of a redirect (another port or host is another
// origin), not when none is given, and the update and install paths give none
void test_token_stays_on_the_first_origin() {
    TestServer first, second;
    Route redirect;
    redirect.status = 302;
    redirect.location = "http://127.0.0.1:" + std::to_string(second.port()) + "/file";
    first.set("/file", redirect);
    second.set("/file", Route("data"));
    tona::update::FetchConfig cfg;
    cfg.allow_http_loopback = true;
    tona::update::FetchRequest req{"http://127.0.0.1:" + std::to_string(first.port()) + "/file", 100, 0, 10, 0, "tok"};
    std::string body;
    EXPECT(tona::update::fetch_text(cfg, req, body).ok && body == "data");
    EXPECT(first.last_headers().at("Authorization") == "Bearer tok");
    EXPECT(!sent_token(second));  // the redirect target never sees it
    req.bearer.clear();
    EXPECT(tona::update::fetch_text(cfg, req, body).ok);
    EXPECT(!sent_token(first) && !sent_token(second));  // no token given, none sent
    // a redirect inside the first origin keeps it
    first.set("/a", [&] {
        Route r;
        r.status = 302;
        r.location = "/b";
        return r;
    }());
    first.set("/b", Route("data"));
    req.url = "http://127.0.0.1:" + std::to_string(first.port()) + "/a";
    req.bearer = "tok";
    EXPECT(tona::update::fetch_text(cfg, req, body).ok && sent_token(first));
    // a request built the way the update and install paths build it has no bearer at all
    const tona::update::FetchRequest plain{req.url, 100, 0, 10};
    EXPECT(plain.bearer.empty());
    // http is refused outside loopback tests, so a token never travels in clear text to a real host
    tona::update::FetchConfig strict;
    req.url = "http://example.org/file";
    EXPECT(!tona::update::fetch_text(strict, req, body).ok);
}

void test_licence_is_stored_next_to_the_model(const fs::path& dir) {
    const std::string body(2000, 'q');
    const in::CatalogEntry e = tiny_entry(body);
    TestServer srv;
    srv.set(file_url(e), Route(body));
    srv.set("/org/tiny/resolve/" + e.revision + "/LICENSE", Route(std::string("MIT text\x1b[31m here\n")));
    const std::string models = (dir / "stored").string();
    EXPECT(in::fetch_model(e, models, source_of(srv, ""), "", [](const std::string&) {}).empty());
    const std::string text = slurp(fs::path(models) / "tiny" / in::kLicenceFile);
    EXPECT(text.starts_with("License: MIT\nText: https://huggingface.co/org/tiny\n") && has(text, "MIT text[31m here"));
    EXPECT(!has(text, "\x1b"));  // a server text never reaches the terminal with its control characters
    EXPECT(in::licence_text(models, e) == text);
    // a repository without a LICENSE file: the link only
    const in::CatalogEntry bare = [&] {
        in::CatalogEntry b = tiny_entry(body);
        b.id = "bare", b.repo = "org/bare";
        return b;
    }();
    srv.set("/org/bare/resolve/" + bare.revision + "/tiny.gguf", Route(body));
    EXPECT(in::fetch_model(bare, models, source_of(srv, ""), "", [](const std::string&) {}).empty());
    EXPECT(has(slurp(fs::path(models) / "bare" / in::kLicenceFile), "has no licence file at this revision"));
    const in::LicenceInfo shipped = in::licence_of(*in::find_entry("ornith-1.5-35b-a3b"));  // MIT notice travels along
    EXPECT(shipped.text_url == "https://raw.githubusercontent.com/ornith-ai/Ornith-1/main/LICENSE");
    // no LICENSE in the repository, but a recorded source of the rights holder (another origin): its text is stored
    in::CatalogEntry rec = tiny_entry(body);
    rec.id = "rec", rec.repo = "org/rec";
    srv.set("/org/rec/resolve/" + rec.revision + "/tiny.gguf", Route(body));
    srv.set("/code-repo/LICENSE", Route(std::string("MIT License\nCopyright (c) the rights holder\n")));
    in::LicenceInfo info = in::licence_of(rec);
    info.text_url = "http://127.0.0.1:" + std::to_string(srv.port()) + "/code-repo/LICENSE";
    const fs::path rdir = fs::path(models) / "rec";
    fs::create_directories(rdir);
    in::store_licence(rec, rdir, source_of(srv, "tok"), info, [](const std::string&) {});
    const std::string rtext = slurp(rdir / in::kLicenceFile);
    EXPECT(has(rtext, "MIT License\nCopyright (c) the rights holder") && !has(rtext, "no licence file"));
    EXPECT(!sent_token(srv));  // no token to the other origin
    // a model that is not downloaded: name and link with a hint
    const std::string unread = in::licence_text((dir / "empty").string(), e);
    EXPECT(has(unread, "License: MIT") && has(unread, "not downloaded"));
}

void test_html_licence_rejected_and_offer_text_urls_are_raw(const fs::path& dir) {
    const std::string body(128, 'q');
    in::CatalogEntry html_only = tiny_entry(body);
    html_only.id = "html-only", html_only.repo = "org/html-only";
    TestServer srv;
    srv.set("/org/html-only/resolve/" + html_only.revision + "/LICENSE",
            Route("   \n\t<!DOCTYPE html><html><body>Model card</body></html>"));
    srv.set("/card-html", Route("<HTML lang=\"en\"><body>Model card</body></HTML>"));
    in::LicenceInfo html_info = in::licence_of(html_only);
    html_info.text_url = "http://127.0.0.1:" + std::to_string(srv.port()) + "/card-html";
    const fs::path hdir = dir / "html-only";
    fs::create_directories(hdir);
    in::store_licence(html_only, hdir, source_of(srv, ""), html_info, [](const std::string&) {});
    const std::string htext = slurp(hdir / in::kLicenceFile);
    EXPECT(!has(htext, "<!DOCTYPE") && !has(htext, "<HTML") && has(htext, "has no licence file at this revision"));

    // HTML on the repo endpoint is skipped and falls through to the plain-text text_url
    in::CatalogEntry fallback = tiny_entry(body);
    fallback.id = "html-fallback", fallback.repo = "org/html-fallback";
    srv.set("/org/html-fallback/resolve/" + fallback.revision + "/LICENSE", Route("<html><body>404</body></html>"));
    srv.set("/plain-license.txt", Route("Apache License\nVersion 2.0\n"));
    in::LicenceInfo fb_info = in::licence_of(fallback);
    fb_info.text_url = "http://127.0.0.1:" + std::to_string(srv.port()) + "/plain-license.txt";
    const fs::path fdir = dir / "html-fallback";
    fs::create_directories(fdir);
    in::store_licence(fallback, fdir, source_of(srv, ""), fb_info, [](const std::string&) {});
    const std::string ftext = slurp(fdir / in::kLicenceFile);
    EXPECT(has(ftext, "Apache License\nVersion 2.0") && !has(ftext, "<html>"));

    // Offer models point to raw plain-text licence URLs rather than HTML model cards
    EXPECT(in::licence_of(*in::find_entry("ministral-3-14b")).text_url ==
           "https://www.apache.org/licenses/LICENSE-2.0.txt");
    EXPECT(in::licence_of(*in::find_entry("cohere-transcribe-2.0")).text_url ==
           "https://www.apache.org/licenses/LICENSE-2.0.txt");
    EXPECT(in::licence_of(*in::find_entry("parakeet-ultra")).text_url ==
           "https://creativecommons.org/licenses/by/4.0/legalcode.txt");
    EXPECT(in::licence_of(*in::find_entry("nemotron-3-diarization")).text_url.ends_with("/raw/main/LICENSE"));
}

}  // namespace

int main() {
    return run("licence", [] {
        TempDir dir("licence");
        test_screen_text_per_class();
        test_licences_to_download();
        test_gated_download(dir.path());
        test_token_stays_on_the_first_origin();
        test_licence_is_stored_next_to_the_model(dir.path());
        test_html_licence_rejected_and_offer_text_urls_are_raw(dir.path());
    });
}
