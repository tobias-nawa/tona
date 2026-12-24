// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Markdown the client builds from the blocks of a page equals, byte for byte, the Markdown the server built from
// the same blocks (engine/testing/data/ocr_markdown_vectors.json: seven recorded pages, the table-free reference pages
// of engine/models/mineru, and a CJK and table case). engine/models/mineru/tests/test_mineru_pipeline.cpp reads the
// same file and renders it with the server's render_markdown.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "client/commands/ocr_markdown.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

using namespace tona::client;
using nlohmann::json;

namespace {

std::string g_vectors;

void test_server_markdown() {
    std::ifstream in(g_vectors + "/ocr_markdown_vectors.json");
    std::stringstream buf;
    buf << in.rdbuf();
    const json file = json::parse(buf.str(), nullptr, false);
    EXPECT(file.is_object() && file["cases"].is_array() && file["cases"].size() >= 9);
    for (const json& c : file["cases"]) {
        const std::string got = blocks_to_markdown(c["body"]["blocks"]);
        const std::string want = c["body"]["markdown"].get<std::string>();
        if (got != want)
            std::fprintf(stderr, "%s differs:\n--- got\n%s\n--- want\n%s\n", c["fixture"].get<std::string>().c_str(),
                         got.c_str(), want.c_str());
        EXPECT(got == want);
    }
}

void test_odd_input() {
    EXPECT(blocks_to_markdown(json::object()).empty() && blocks_to_markdown(json::array({1, "x", nullptr})).empty());
    EXPECT(blocks_to_markdown(json::array({{{"type", "table"}, {"content", "<table></table>"}}})).empty());
}

}  // namespace

int main(int argc, char** argv) {
    g_vectors = argc > 1 ? argv[1] : ".";
    return tona::test::run("client_ocr_markdown", [] {
        test_server_markdown();
        test_odd_input();
    });
}
