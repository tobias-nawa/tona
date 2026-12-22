// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The list of request fields the server reads (api.cpp, read_fields) must not go stale: a source file that reads a
// top-level field of a request body which the list does not know would make the server drop that field's value
// without the response header X-Tona-Ignored-Fields, and, the other way, name it as ignored although it acts on it.
// The test scans the request code for reads of the body ("r" in the parsers, "body" in the routes).
#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "server/api_internal.h"
#include "testing/test_support.h"

namespace {

namespace fs = std::filesystem;

std::string read_file(const fs::path& p) {
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// The keys read directly from the variable `base`: base["k"], base.contains("k"), base.value("k", ...), base.find("k"),
// opt(base, "k", ...) and ranged(base, "k", ...). A read of a nested object (r["thinking"].value("type")) is not one.
std::set<std::string> keys_read(const std::string& src) {
    static const std::regex kRead(
        R"re(\b(?:r|body|in\.body)(?:\[\s*"(\w+)"\s*\]|\.(?:contains|value|find|at)\(\s*"(\w+)")|\b(?:opt|ranged)\(\s*(?:r|body)\s*,\s*"(\w+)")re");
    std::set<std::string> out;
    for (std::sregex_iterator it(src.begin(), src.end(), kRead), end; it != end; ++it)
        for (size_t g = 1; g <= 3; g++)
            if ((*it)[g].matched) out.insert((*it)[g].str());
    return out;
}

void check(const fs::path& file, const std::set<std::string>& known, const char* api, bool must_read = true) {
    const std::set<std::string> read = keys_read(read_file(file));
    EXPECT(!must_read || !read.empty());  // the scan found the reads at all
    for (const std::string& k : read) {
        if (known.contains(k)) continue;
        std::fprintf(stderr, "%s reads the body field \"%s\", which read_fields(%s) does not list\n",
                     file.filename().string().c_str(), k.c_str(), api);
        EXPECT(false);
    }
}

void test_every_read_field_is_listed() {
    const fs::path src = TONA_SERVER_SRC;
    std::set<std::string> both = tona::server::read_fields(true);
    both.insert(tona::server::read_fields(false).begin(), tona::server::read_fields(false).end());
    check(src / "api_openai.cpp", tona::server::read_fields(true), "openai");
    check(src / "api_anthropic.cpp", tona::server::read_fields(false), "anthropic");
    // read_sampling serves both APIs: its fields must be listed for both
    for (const std::string& k : keys_read(read_file(src / "api.cpp"))) {
        const bool sampling = k.find("penalty") != std::string::npos || k == "min_p" || k == "logit_bias";
        if (sampling)
            EXPECT(tona::server::read_fields(true).contains(k) && tona::server::read_fields(false).contains(k));
    }
    check(src / "api.cpp", both, "either");                   // read_sampling and the checks serve both APIs
    check(src / "context/context_hook.cpp", both, "either");  // session scope: user, metadata, prompt_cache_key
    for (const char* f : {"routes_openai.cpp", "routes_anthropic.cpp", "routes_common.cpp", "job.cpp"})
        check(src / f, both, "either", false);  // read none today; a read added there must be listed
}

// The scan itself: it must see the reads it is meant to see
void test_scan_sees_the_patterns() {
    const std::set<std::string> got = keys_read(
        R"(r["a"] r.contains("b") r.value("c", 1) opt(r, "d", 0) body["e"] ranged(r, "f", 0, 1, 0) in.body.find("g")
           r["x"].value("not_top", 1) opt(r["x"], "not_top2", 0) rr["not_this"] r.items())");
    EXPECT((got == std::set<std::string>{"a", "b", "c", "d", "e", "f", "g", "x"}));
}

}  // namespace

int main() {
    return tona::test::run("test_request_fields", [] {
        test_scan_sees_the_patterns();
        test_every_read_field_is_listed();
    });
}
